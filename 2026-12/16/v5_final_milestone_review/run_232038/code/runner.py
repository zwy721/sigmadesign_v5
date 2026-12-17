"""Persistent FP32 GPU ensemble of workers. A wave barrier separates source from second pass."""
from probe import *
from common_io import *
import subprocess
from collections import Counter

def invariant():
 assert not (O/'STOP.json').exists(),'check recorded incident before resuming'
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
 for line in (O.parent/'checks/source.sha256').read_text().splitlines():
  h,p=line.split('  ',1);assert digest(p)==h
 assert all(digest(O/p)==v for p,v in readj(O/'FROZEN.json').items())
 assert readj(O.parent/'checks/stage0.json')[O.name]['protocol']==version
 lock=readj(O/'SAMPLER_LOCK.json')
 assert all(digest(O.parent/p)==v for p,v in lock.items())
 return lock

def batches(panel):
 if panel=='high':jobs=[(i,s) for i in proto['first32']+proto['next96'] if int(rows[i]['N'])>=7 for s in proto['seeds']]
 elif panel=='engineering':jobs=[tuple(j) for j in proto[panel]]
 else:
  order=lambda i:(int(rows[i]['nodes'])//100,int(rows[i]['N']),int(rows[i]['options']),i)
  jobs=[(i,s) for i in sorted(proto[panel],key=order) for s in proto['seeds']]
 return [jobs[j:j+4] for j in range(0,len(jobs),4)]

def launch(cap):
 torch.cuda.set_per_process_memory_fraction(cap)
 free,total=verify_gpu()
 assert free>total*.2
 c.archive=PREV
 c.sample.cache_clear()
 activate(arms[0])
 setup('cuda:0')
 assert not c.enc.training and not c.dec.training
 assert str(next(c.dec.parameters()).device)==str(next(c.d.parameters()).device)=='cuda:0'
 assert not torch.backends.cuda.matmul.allow_tf32
 assert not torch.backends.cudnn.allow_tf32 and not torch.is_autocast_enabled()
 assert torch.get_float32_matmul_precision()=='highest'
 for module in (c.enc,c.dec,c.d):
  assert all(x.dtype==torch.float32 and not x.requires_grad for x in module.parameters())
 select_bank(arms[0]);torch.cuda.synchronize()
 print('fp32 tf32 off',os.getpid(),flush=True)
 print('worker',os.getpid(),str(c.dev),c.enc.width,'eval, frozen')

def task(jobs,arm,reg):
 tick=time.perf_counter()
 try:raw=simulate(jobs,arm,reg)
 except torch.cuda.OutOfMemoryError:
  if len(jobs)==1:raise
  raw=None
 if raw is None:
  torch.cuda.empty_cache()
  with open(O/'logs/oom.log','a') as f:print(arm,jobs,file=f)
  mid=len(jobs)//2
  return task(jobs[:mid],arm,reg)+task(jobs[mid:],arm,reg)
 elapsed=time.perf_counter()-tick
 active=sum(x['row']['steps']>0 for x in raw)
 outrows=[]
 for item in raw:
  row=item['row']
  row.update(pack_s=elapsed,pack_size=len(jobs),worker=os.getpid(),
   pack_share_s=elapsed/active if active and row['steps'] else (elapsed/len(jobs) if not active else 0.))
  dump(loc(arm,row['id'],row['seed']),item)
  outrows.append(row)
 return outrows
def worker(work,reply,cap):
 try:
  launch(cap)
  reply.put(('ready',os.getpid()))
  while True:
   job=work.get()
   if job is None:return
   jobs,arm=job
   start=time.perf_counter()
   data=task(jobs,arm,False)
   torch.cuda.synchronize()
   reply.put(('batch',len(data),sum(not r['complete'] for r in data),time.perf_counter()-start,torch.cuda.max_memory_reserved(),sum(r['steps'] for r in data)))
 except BaseException:reply.put(('error',traceback.format_exc()))

def done(arm,pair):
 p=loc(arm,*pair)
 if not p.exists():return False
 a=readj(p)
 assert a['protocol']==version
 return not a['row']['complete'] or p.with_suffix('.pt').exists()
def sweep(code):
 check=readj(O/'checks/calibration.json')
 assert check['ok'] and check['protocol']==proto['basis']['baseline_protocol']

 free,total=verify_gpu()
 workers=min(4,int((free/total-.17)/.179))
 if workers<4:raise RuntimeError('insufficient free memory on physical 0')
 cap=(free/total-.18)/workers
 print('workers',workers,'cap',cap,'free',free)
 ctx=mp.get_context('spawn');q=ctx.Queue();reply=ctx.Queue()
 tick=time.perf_counter()
 procs=[ctx.Process(target=worker,args=(q,reply,cap)) for _ in range(workers)]
 for p in procs:p.start()
 pids=[p.pid for p in procs]
 try:
  def receive():
   while True:
    try:msg=reply.get(timeout=4.)
    except queue.Empty:
     if any(not w.is_alive() for w in procs):raise RuntimeError('a worker exited')
     continue
    if msg[0]=='error':raise RuntimeError(msg[1])
    return msg
  for _ in procs:assert receive()[0]=='ready'
  startup=time.perf_counter()-tick
  for panel in ['test','singles']:
   if not proto[panel]:continue
   plan=arms
   for arm in plan:
    start=time.perf_counter()
    packs=batches(panel)
    if arm.endswith('SPARSE'):
     chosen=[]
     for i,sd in sum(packs,[]):
      r=readj(loc(arms[0],i,sd))['row']
      if r['eligible'] and not r['success']:chosen.append((i,sd))
     dump(O/'checks'/(panel+'_trigger.json'),chosen)
     packs=[chosen[j:j+4] for j in range(0,len(chosen),4)]
    todo=[v for v in packs if not all(done(arm,j) for j in v)]
    if not packs:
     with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(dict(panel=panel,arm=arm,n=0,wall_s=time.perf_counter()-start,steps=0)),file=f)
    if not todo:continue
    n=sum(map(len,todo));planned=sum(map(len,packs))
    completed=0;err=0;peak=0;steps=0
    print(time.strftime('%T'),'starting',panel,arm,n)
    for jobs in todo:q.put((jobs,arm))
    while completed<n:
     _,m,bad,seconds,reserved,added=receive()
     completed+=m;err+=bad;peak=max(peak,reserved);steps+=added
     elapsed=time.perf_counter()-start
     progress('RUNNING',arm=arm,panel=panel,worker_pids=pids,planned=planned,done=planned-n+completed,elapsed_s=round(elapsed,1),eta_wave_s=round(elapsed*(n-completed)/completed),no_output=err,last_pack_s=round(seconds,2),steps=steps)
    if arm.endswith('SPARSE'):
     picks=[]
     for i,sd in chosen:
      b=readj(loc(arms[0],i,sd))['row'];v=readj(loc(arm,i,sd))['row']
      assert v['complete'] and v['steps']==9
      adopt=v['success'] or (v.get('min_nonbond_A') or 0)>(b.get('min_nonbond_A') or 0)
      picks.append([i,sd,int(adopt)])
     dump(O/'checks'/(panel+'_adopt.json'),picks)
    info=dict(panel=panel,arm=arm,n=n,wall_s=time.perf_counter()-start,workers=pids,no_output=err,peak_worker_MiB=peak//2**20,steps=steps,pack_limit=4,clock=time.strftime('%F %T %z'))
    print(info);note(f'{panel} {arm} 结算 {n} 条，未输出 {err} 条，运动 {steps} 次，用时 {elapsed:.1f} 秒。')
    with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(info),file=f)
    export(O/'shards'/f'{panel}_{arm}.csv',[readj(loc(arm,*j))['row'] for pack in packs for j in pack])
  elapsed=time.perf_counter()-tick
  name='full'
  dump(O/'checks'/(name+'_complete.json'),dict(protocol=version,clock=time.strftime('%F %T %z'),wall_s=elapsed,startup_s=startup,worker_pids=pids))
  progress(name.upper()+'_COMPLETE',wall_s=elapsed)
 finally:
  q.cancel_join_thread()
  if sys.exc_info()[0] is not None:
   for p in procs:
    if p.is_alive():p.terminate()
  else:
   for p in procs:q.put(None)
  for p in procs:p.join(timeout=30)
  for p in procs:
   if p.is_alive():p.terminate();p.join()
if __name__=='__main__':
 try:
  code=invariant()
  if not (O/'checks/full_complete.json').exists():sweep(code)
  progress('INFERENCE_COMPLETE')
 except BaseException:
  if not (O/"STOP.json").exists():dump(O/"STOP.json",dict(failure=traceback.format_exc()))
  progress('HALTED',failure=traceback.format_exc())
  raise
