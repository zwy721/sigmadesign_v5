"""Only this endpoint runs the gated experiment. One visible, UUID-checked GPU."""
import multiprocessing as mp,queue
from device import verify_gpu
from postprocess import *
def gate():
    proof=read(out/'INTERFACE_CHECK.json')
    assert proof['passed'] and proof['device']=='cuda:0' and proof['cycle']['rigid_device']=='cuda:0'
    assert proof['config']==sha(out/'FROZEN.json')
    for name,value in proof['sources'].items():assert sha(out/'scripts'/name)==value,name
    for k,v in read(out/'FROZEN.json').items():assert sha(out/k)==v
    for i,r in rows.items():
        assert sha(archive/'inputs'/f'{i}.pt')==r['input_sha']
        assert sha(assess.audit/'layouts'/f'{i}.pt')==r['eval_sha']
    assert all(sha(p)==h for p,h in read(out/'ASSETS.json')['assets'].items())
    src={p.name:sha(p) for p in (out/'scripts').glob('*.py') if p.name not in ['report.py','verify.py']}
    src['run.sh']=sha(out/'run.sh')
    if (out/'RUNTIME_LOCK.json').exists():assert read(out/'RUNTIME_LOCK.json')==src
    else:save(out/'RUNTIME_LOCK.json',src)
    return verify_gpu()

def worker(q,reply,mem):
    try:
        verify_gpu()
        torch.cuda.set_per_process_memory_fraction(mem)
        setup('cuda:0')
        with torch.no_grad():
            t=state(43,14317,{0:0})
            predict([t],0);advance([t],0)
        torch.cuda.synchronize()
        reply.put(('ready',os.getpid(),str(next(c.enc.parameters()).device),str(next(c.dec.parameters()).device)))
        while True:
            item=q.get()
            if item is None:break
            dest,jobs,batch=item
            torch.cuda.reset_peak_memory_stats()
            try:
                records,cost=simulate(jobs,batch,oracle)
                torch.cuda.synchronize()
                for j,group in records.items():
                    fp,_=paths_for(dest,j)
                    tmp=fp.with_suffix('.pt.tmp')
                    torch.save(group,tmp);tmp.replace(fp)
                reply.put(('done',jobs,cost,torch.cuda.max_memory_reserved()))
                del records
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                reply.put(('oom',jobs,batch))
            except Exception:
                reply.put(('error',jobs,traceback.format_exc()))
    except Exception:reply.put(('worker_failed',traceback.format_exc()))

def jobs_for(split):
    ids=[i for i,r in rows.items() if r['split']==split]
    def size(i):
        a=rows[i]
        return (int(a['pocket_nodes'])+int(a['atoms'])+3*int(a['N']),int(a['pocket_edges']),int(a['pairs']))
    return [(i,seed) for i in sorted(ids,key=size,reverse=True) for seed in cfg['seeds']]

class Service:
    def __init__(self,cpu,ctx,n):
        self.tasks=ctx.Queue();self.response=ctx.Queue();self.work=[];self.cpu=cpu
        free,total=verify_gpu()
        cap=(free/total-.20)/n
        if cap<=0:raise RuntimeError('insufficient reserve')
        for _ in range(n):
            p=ctx.Process(target=worker,args=(self.tasks,self.response,cap))
            p.start();self.work.append(p)
        self.ready=[]
        for p in self.work:
            msg=self.response.get(timeout=320)
            if msg[0]!='ready':raise RuntimeError(msg)
            self.ready.append(msg)
    def finish(self):
        for _ in self.work:self.tasks.put(None)
        for p in self.work:p.join()
    def execute(self,folder,items,batch,tag):
        folder.mkdir(exist_ok=True,parents=True)
        n=len(self.work);workers=self.ready;pre=time.time()
        futures={};errors=[];retries=0;peak=0;computations=[]
        pending=[];bad=[]
        for job in items:
            fp,jp=paths_for(folder,job)
            if jp.exists():continue
            if fp.exists():futures[job]=self.cpu.apply_async(post,((fp,jp),))
            else:pending.append(job)
        count=len(pending)
        # One or two paired jobs per queue item. Batch the expanded graphs using exact node/edge budgets.
        group=2 if batch>1 and len(pending)>=2*n else 1
        for j in range(0,count,group):self.tasks.put((folder,pending[j:j+group],batch))
        left=count
        print('start',tag,n,batch,count,pre,flush=True)
        while left:
            try:msg=self.response.get(timeout=.5)
            except queue.Empty:
                if any(p.exitcode is not None for p in self.work):raise RuntimeError('GPU worker stopped')
                msg=None
            free,total=torch.cuda.mem_get_info();peak=max(peak,total-free)
            if free<.15*total:raise RuntimeError('insufficient GPU reserve')
            if not msg:continue
            if msg[0]=='worker_failed':raise RuntimeError(msg[1])
            tasks=msg[1]
            if msg[0]=='oom':
                retries+=1
                if len(tasks)==1 and msg[2]==1:raise RuntimeError('GPU OOM at minimum batch')
                for j in tasks:self.tasks.put((folder,[j],max(1,msg[2]//2)))
                continue
            if msg[0]=='error':
                if len(tasks)>1:
                    for j in tasks:self.tasks.put((folder,[j],1))
                    continue
                job=tasks[0];fp,jp=paths_for(folder,job)
                err=msg[2];print('ERROR',job,err,flush=True)
                bad.append((job,err))
                store_json(jp,dict(results=[header(*job,a)|dict(status='inference_error',error=err) for a in cfg['arms']],trace=[]))
                left-=1
                if len(bad)>=2:raise RuntimeError('repeated inference errors, inspect logs')
                continue
            left-=len(tasks);computations.append(msg[2])
            for j in tasks:futures[j]=self.cpu.apply_async(post,(paths_for(folder,j),))
            elapsed=time.time()-pre
            print(json.dumps(dict(tag=tag,done=count-left,total=count,elapsed=elapsed,
                ETA_s=elapsed*left/(count-left),jobs=tasks,reserved=msg[3],**msg[2])),flush=True)
        for j,f in futures.items():
            failures=f.get(timeout=300)
            if failures:print('post issue',j,failures,flush=True)
            errors.extend(failures)
        for j in items:
            for r in read(paths_for(folder,j)[1])['results']:
                if r['status']!='ok' and not errors:errors.append((r['status'],r['error'][-300:]))
        elapsed=time.time()-pre
        report=dict(tag=tag,workers=n,batch=batch,group=group,processes=workers,start=pre,end=time.time(),seconds=elapsed,count=count*3,
            per_minute=count*180/elapsed,peak_device_MiB=round(peak/2**20),errors=len(errors)+3*len(bad),oom=retries,
            detail=errors[:3],physical_docking=sum(x['physical_pose'] for x in computations),physical_connector=sum(x['physical_connector'] for x in computations))
        print('TIME',report,flush=True);return report
def bench(pool,ctx):
    root=out/'benchmark'
    items=[(i,cfg['bench']['seed']) for i in cfg['bench']['ids']]
    runs=[]
    for n in (1,2,4):
        free,total=verify_gpu()
        if n>1 and (runs[-1]['peak_device_MiB']*2*1024**2>free-.20*total or runs[-1]['oom']):break
        if n==4 and runs[-1]['per_minute']<.90*runs[-2]['per_minute']:break
        service=Service(pool,ctx,n)
        try:
            for batch in ([1,4] if n==1 else [4]):
                name=f'{n}x{batch}';folder=root/name;log=root/(name+'.json')
                if log.exists():
                    results=read(log)
                else:
                    results=service.execute(folder,items,batch,name)
                    save(log,results)
                runs.append(results)
                if results['errors']:raise RuntimeError(results['detail'])
        finally:service.finish()
    good=[r for r in runs if not r['errors'] and not r['oom'] and r['count']==3*len(items)]
    if not good:raise RuntimeError('no stable configuration')
    choice=min(good,key=lambda r:r['seconds'])
    save(out/'BENCHMARK.json',dict(trials=runs,selected=choice));print('winner',choice['tag'],flush=True)

def formal(pool,ctx):
    win=read(out/'BENCHMARK.json')['selected']
    n,b=win['workers'],win['batch']
    while True:
        service=Service(pool,ctx,n)
        try:
            for split in ['DEV','MAIN']:
                items=jobs_for(split)
                if all(paths_for(out/'shards',j)[1].exists() for j in items):
                    if split=='DEV':assert (out/'DEVELOPMENT.json').exists()
                    continue
                report=service.execute(out/'shards',items,b,split)
                save(out/'logs'/f'{split}_{int(report["start"])}.json',report)
                if split=='DEV':
                    if report['errors']:raise RuntimeError('development error, main gated')
                    results=sum([read(paths_for(out/'shards',j)[1])['results'] for j in items],[])
                    assert len(results)==90 and all(v['NFE']==17 for v in results)
                    assert all(v['first_sha'] for v in results)
                    save(out/'DEVELOPMENT.json',dict(total=len(results),valid_interface=True,config=sha(out/'FROZEN.json'),
                        forward_with_conditions=sum(v['empty_steps']<17 for v in results),
                        projected_main_seconds=576*60/report['per_minute']))
            return
        except RuntimeError as exc:
            if 'OOM' not in str(exc) and 'reserve' not in str(exc):raise
            if b>1:b=max(1,b//2)
            elif n>1:n//=2
            else:raise
        finally:service.finish()

if __name__=='__main__':
    import warnings
    gate()
    ctx=mp.get_context('spawn')
    log=(out/'logs'/f'{sys.argv[1]}-{int(time.time())}.log').open('a',buffering=1)
    sys.stdout=log
    try:
        with ctx.Pool(4,init_post) as pool:
            if sys.argv[1]=='bench':bench(pool,ctx)
            else:formal(pool,ctx)
    except Exception:
        traceback.print_exc(file=log);raise
    finally:log.close()
