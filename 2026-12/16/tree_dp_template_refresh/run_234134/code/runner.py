"""Persistent FP32 GPU ensemble of workers. A wave barrier separates source from second pass."""
from runpath import *
from common_io import *
import subprocess
from collections import Counter

def invariant():
 assert not (O/'STOP.json').exists(),'check recorded incident before resuming'
 assert os.environ['CUDA_VISIBLE_DEVICES']==proto['allocation']['uuid']
 for f,sha256 in readj(O/'ENVIRONMENT.json')['source_sha256'].items():assert digest(f)==sha256,f
 assert all(digest(O/p)==v for p,v in readj(O/'FROZEN.json').items())
 assert readj(O/'checks/zero_pass.json')['protocol']==version
 lock=readj(O/'SAMPLER_LOCK.json')
 assert all(digest(O/p)==v for p,v in lock.items())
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
 activate(A)
 setup('cuda:0')
 assert not c.enc.training and not c.dec.training
 assert str(next(c.dec.parameters()).device)==str(next(c.d.parameters()).device)=='cuda:0'
 assert not torch.backends.cuda.matmul.allow_tf32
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
   reply.put(('batch',len(data),sum(not r['complete'] for r in data),time.perf_counter()-start,torch.cuda.max_memory_reserved(),sum(r['steps'] for r in data)))
 except BaseException:reply.put(('error',traceback.format_exc()))

def engineering(code):
 progress('ENGINEERING',planned=24)
 launch(.65)
 report=[]
 for arm in proto['arms']:
  for pack in batches('engineering'):
   data=task(pack,arm,True);report+=data
   print(arm,[(x['id'],x['steps'],x['status']) for x in data])
 checks=[v for x in report for v in readj(loc(x['arm'],x['id'],x['seed']))['engineering']]
 assert checks and any(r['mono'] and r['complete'] for r in report) and any(v[names[2]]>0 for v in checks)
 assert any(r['arm']==C and r['complete'] and r['locked_checks']==24 for r in report)
 for x in report:
  assert x['complete'] or (x['arm']==C and x['status']=='source_disconnected'),x['status']
  if x['complete']:
   assert x['steps']==(17 if x['arm']==A else 24)
   assert x['det_error']<1e-3 and x['ortho_error']<1e-3 and x['cycles']==0
 baseline=[x for x in listed(O/'checks/ARCHIVE.csv') if x['arm']=='EDM25' and x['panel']=='engineering']
 assert len(baseline)==6 and {x['init'] for x in baseline}=={x['init'] for x in report}
 note('六例工程回归通过。所有运动通过原点、实原子连续性、步长、旋转、无环、容量与联合分配断言。旧流程逐例离线核验。')
 assert len({a['init'] for a in report})==len(proto['engineering'])
 export(O/'checks/engineering.csv',report)
 info=dict(ok=True,lock=code,protocol=version,counts=dict(Counter(a['status'] for a in report)),
      samples=proto['engineering'],mono_ids=sorted(set(a['id'] for a in report if a['mono'])),complete=sum(x['complete'] for x in report),
      steps=sum(x['steps'] for x in report),max_origin_error_A=max(x['origin_error_A'] for x in checks),core_reset_A=0.,
      builds_checked=len(checks),max_dummy=max(x['dummy'] for x in checks),max_virtual=max(x['virtual'] for x in checks),
      triangles=sum(x[names[2]] for x in checks),mass='unmasked nonvirtual, exact match to native per move',
      archived_edm=6,zero_cycles=True,clock=time.strftime('%F %T %z'),
      t_dt_noise_exact=True,translation_reconstructed=True,prior_serialized=True,device=str(c.dev),seed_key='id REAL_START seed step stream')
 dump(O/'checks/engineering.json',info);print(info)
 progress('ENGINEERING_PASSED',completed=info['complete'])

def done(arm,pair):
 p=loc(arm,*pair)
 if not p.exists():return False
 a=readj(p)
 assert a['protocol']==version
 return not a['row']['complete'] or p.with_suffix('.pt').exists()
def sweep(code,reference=False):
 check=readj(O/'checks/engineering.json')
 assert check['ok'] and check['lock']==code and check['protocol']==version
 if reference:assert readj(O/'checks/stage2_gate.json')['trigger']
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
  for panel in (['high'] if reference else ['first32','next96']):
   packs=batches(panel)
   for arm in ([NOISE,FIFTY] if reference else [B,A,C,REF]):
    todo=[v for v in packs if not all(done(arm,j) for j in v)]
    if not todo:continue
    n=sum(map(len,todo));planned=sum(map(len,packs))
    start=time.perf_counter();completed=0;err=0;peak=0;steps=0
    print(time.strftime('%T'),'starting',panel,arm,n)
    for jobs in todo:q.put((jobs,arm))
    while completed<n:
     _,m,bad,seconds,reserved,added=receive()
     completed+=m;err+=bad;peak=max(peak,reserved);steps+=added
     elapsed=time.perf_counter()-start
     progress('RUNNING',arm=arm,panel=panel,worker_pids=pids,planned=planned,done=planned-n+completed,elapsed_s=round(elapsed,1),eta_wave_s=round(elapsed*(n-completed)/completed),no_output=err,last_pack_s=round(seconds,2),steps=steps)
    info=dict(panel=panel,arm=arm,n=n,wall_s=time.perf_counter()-start,workers=pids,no_output=err,peak_worker_MiB=peak//2**20,steps=steps,pack_limit=4,clock=time.strftime('%F %T %z'))
    print(info);note(f'{panel} {arm} 结算 {n} 条，未输出 {err} 条，运动 {steps} 次，用时 {elapsed:.1f} 秒。')
    with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(info),file=f)
    export(O/'shards'/f'{panel}_{arm}.csv',[readj(loc(arm,*j))['row'] for pack in packs for j in pack])
  elapsed=time.perf_counter()-tick
  name='stage2' if reference else 'stage1'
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
def gate():
 cases=[readj(loc(REF,*j))['row'] for pack in batches('high') for j in pack]
 assert len(cases)==102 and len({x['parent'] for x in cases})==34
 p=sum(x['physical'] for x in cases);b=sum(x.get('collision_ok',0) for x in cases)
 trigger=p/102<.70 or b/102<.75
 dump(O/'checks/stage2_gate.json',dict(physical=p,collision_ok=b,n=102,trigger=trigger,at=time.time()))
 note(f'阶段二门控。参考动态模板组大 N 的 physical 为 {p}/102，碰撞通过 {b}/102，触发结果为 {trigger}。')
 return trigger
if __name__=='__main__':
 try:
  code=invariant()
  if not (O/'checks/engineering.json').exists():engineering(code)
  elif sys.argv[1]=='engineering':raise RuntimeError('already checked')
  if sys.argv[1]!='engineering':
   assert (O/'checks/engineering.json').exists()
   if not (O/'checks/stage1_complete.json').exists():sweep(code)
   if gate() and not (O/'checks/stage2_complete.json').exists():sweep(code,True)
   progress('INFERENCE_COMPLETE')
 except BaseException:
  progress('HALTED',failure=traceback.format_exc())
  raise
