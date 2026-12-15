"""Shared sampling entry for collection, development and single-use holdout."""
from roll import *
from rematch import rematch_fixed_edges,physical_edges
from datetime import datetime
import signal
def gate():
 proof=readj(O/'checks/regression_pass.json')
 assert proof['ok'] and digest(O/'code/roll.py')==proof['source']
 assert proof['guards']==digest(O/'GEOMETRY_GUARDS.json')
 assert not (O/'STOP.json').exists()
 for p,v in proto['version']['sources'].items():assert digest(p)==v,p
 for k,v in readj(O/'FROZEN.json').items():assert digest(O/k)==v
 lock(O/'SAMPLER.json',dict(geometry=proof['guards'],regression=proof['source'],engine=digest(__file__),manifest=digest(O/'train_manifest.csv'),version=version))
 return readj(O/'GEOMETRY_GUARDS.json')
@lru_cache(1)
def label_index():
 return {int(v['id']):v for f in ('train','test') if (O/(f+'_manifest.csv')).exists() for v in listed(O/(f+'_manifest.csv'))}
@lru_cache(32)
def labels(i):
 path=O/'labels'/f'{i}.pt'
 assert digest(path)==label_index()[i]['label_sha']
 return saved(path)
@lru_cache(48)
def reference(i):
 s=sample(i);target=labels(i)['targets']
 assert tuple(f['body'] for f in labels(i)['fragments'])==s.keys
 y,z=supervision(s.l,target)
 ref={tuple(s.atoms[e].tolist()):'SINGLE' for e in (y>0).nonzero().flatten().tolist()}
 offsets=np.cumsum([0]+[len(b['q']) for b in s.l.bodies])
 for r in target['unreachable']:
  pair=tuple(sorted(int(offsets[f])+a for f,a in r['atoms']))
  assert pair not in ref
  ref[pair]=r['bond']
 assert len(ref)==int(label_index()[i]['truth'])
 return s.keys,ref
assess.reference=reference
def finalize(t,arm):
 s=sample(t.i)
 row=dict(id=t.i,parent=int(rows[t.i]['parent']),seed=t.seed,N=s.n,model=t.model,arm=arm,status=t.status,error=t.error.splitlines()[-1] if t.error else '',steps=t.nfe,heads=t.heads,init=t.init,
  warnings=sum(bool(v.get('warnings')) for v in t.trace),first=json.dumps(t.decisions[0]['graph'],sort_keys=True),success=0,physical=0,
  truth=int(label_index()[t.i]['truth']),saved=len(t.frames),prior_max_A=max(t.initial_radius))
 attempts=[d['attempts'] for d in t.decisions.values()]
 row.update(retry_events=sum(len(v)>1 for v in attempts),aromatic_rejected=sum(e['status']=='native_aromatic' for v in attempts for e in v),failure_class=attempts[-1][-1]['status'] if t.error else '')
 for phase in ['a','b','c']:
  row.update({phase+'_'+k:0 for k in ('physical','success','absolute','all_atoms','connected','valid','collision_ok','region_ok','geometry')})
 if t.trace:row.update(max_COM_jump=max(e['centroid_step_A'] for e in t.trace),max_atom_jump=max(e['atom_step_A'] for e in t.trace),peak_radius=max(e['max_radius_A'] for e in t.trace))
 if not t.error:
  assert t.nfe==17 and len(t.trace)==17
  sel,capped,passed=assess.final(s,t.logits)
  obs=pose(s,t.T,t.R,17)
  q=assess.quality(s,t.T,t.R,sel,obs)
  z=[x.numpy() for x in t.logits['z'].split(s.count)] if s.count else []
  rematch,info=rematch_fixed_edges(s,physical_edges(s,t.h.sel),z,t.h.sel)
  last=assess.quality(s,t.T,t.R,t.h.sel,obs)
  tpl=assess.quality(s,t.T,t.R,rematch,obs)
  assert last['bond_lengths_A']==tpl['bond_lengths_A'] and t.h.sel.keys()==rematch.keys()
  row.update(rematched=json.dumps(rematch,sort_keys=True),rematch_reason=info['reason'],readout_endpoint_change=int(sel.keys()!=rematch.keys()),template_change=int(rematch!=t.h.sel))
  assert q['rigid']
  atoms=int(len(obs.core_pos)==s.mol.GetNumAtoms()==len(s.f))
  absolute=int(bool(sel) and not q['short'] and not q['long'])
  physical=int(absolute and atoms and q['connected'] and q['valid'] and q['collision_ok'] and q['region_ok'])
  for prefix,qual,g in [('a',last,t.h.sel),('b',tpl,rematch),('c',q,sel)]:
   assert qual['rigid']
   ab=int(bool(g) and not qual['short'] and not qual['long'])
   phy=int(ab and atoms and qual['connected'] and qual['valid'] and qual['collision_ok'] and qual['region_ok'])
   row.update({prefix+'_'+key:qual[key] for key in ['connected','valid','geometry','collision_ok','region_ok','bad_direction','short','long','bad_length','pred_MAE','bond_lengths_A','nonbond_clashes','pocket_clashes']})
   row.update({prefix+'_physical':phy,prefix+'_success':int(qual['success'] and atoms and (s.n==1 or bool(g))),prefix+'_absolute':ab,prefix+'_all_atoms':atoms})
  assert row['a_physical']==row['b_physical'] and row['c_physical']==physical
  row.update(q)
  row.update(assess.compare(s,sel,q))
  row.update(success=int(q['success'] and atoms and (s.n==1 or bool(sel))),physical=physical,absolute=absolute,all_atoms=atoms,
    output=json.dumps(sel,sort_keys=True),limited=capped,last=json.dumps(t.h.sel,sort_keys=True),last_success=last['success'],
    template_only_flip=int(sel.keys()==t.h.sel.keys() and last['success']!=q['success']),terminal=hash_t(t.T,t.R))
 return row
def save_path(t,dest,save_frames):
 tag=pkey(t.i,t.seed);s=sample(t.i)
 meta=dict(id=t.i,parent=rows[t.i]['parent'],seed=t.seed,version=version,keys=s.keys,input_sha=rows[t.i]['input_sha'],
     decisions=t.decisions,steps=t.trace,status=t.status,error=t.error,model=t.model,arm=t.arm)
 if save_frames:
  atomic(dest/(tag+'.pt'),dict(id=t.i,parent=rows[t.i]['parent'],seed=t.seed,keys=s.keys,version=version,frames=t.frames,
     decisions=t.decisions,status=t.status,failed=t.error,nfe=t.nfe,model=t.model,
     source=readj(dest/'version.json'),native=proto['assets']['assets'][os.environ['SIGMADOCK_CHECKPOINT']],
     input_sha=rows[t.i]['input_sha'],units='T native x2.7 A, local q in A, pocket local',feature='isolated connector v5',
     atom_fragment=s.f,site_atom=s.l.site_atom,layout_sig=hash_t(s.l.q,s.f,s.l.site_atom,s.l.pairs)))
 result=finalize(t,t.arm)
 dump(dest/(tag+'.json'),dict(row=result,**meta))
 return result
def safe_batch(jobs,dest,arm,tag,G,cache):
 try:paths=simulate(jobs,arm,tag,G,cache)
 except torch.cuda.OutOfMemoryError:
  if len(jobs)==1:raise
  paths=None
 if paths is None:
  torch.cuda.empty_cache()
  with open(O/'logs/oom.log','a') as f:print(tag,jobs,file=f)
  n=len(jobs)//2
  return safe_batch(jobs[:n],dest,arm,tag,G,cache)+safe_batch(jobs[n:],dest,arm,tag,G,cache)
 return [save_path(t,dest,cache) for t in paths]
def worker(work,answer,G,test,cap):
 try:
  torch.cuda.set_per_process_memory_fraction(cap)
  setup_gpu(test=test)
  original={k:v.detach().cpu().clone() for k,v in c.dec.state_dict().items()}
  active='C0'
  answer.put(('ready',os.getpid(),str(c.dev)))
  while True:
   task=work.get()
   if not task:break
   jobs,dest,arm,tag,ckpt,cache=task
   if active!=tag:
    new=original if tag=='C0' else saved(ckpt)['decoder']
    c.dec.load_state_dict(new,strict=True);active=tag;c.dec.eval()
   started=time.time()
   data=safe_batch(jobs,dest,arm,tag,G,cache)
   answer.put(('batch',len(data),sum(x['status']!='ok' for x in data),time.time()-started,torch.cuda.max_memory_reserved()))
 except BaseException:
  answer.put(('error',traceback.format_exc()))
def handle_signal(*_):raise TimeoutError('stage deadline')
def getrow(dest,key):return readj(dest/(pkey(*key)+'.json'))['row']
def jobs_for(ids,seeds,manifest):
 order={int(v['id']):(int(v['nodes'])//100,int(v['N']),int(v['options']),int(v['id'])) for v in manifest}
 return [(i,seed) for i in sorted(ids,key=order.get) for seed in seeds]
def sweep(specs,stop,section='train'):
 G=gate()
 verify_gpu()
 ctx=mp.get_context('spawn');q=ctx.Queue();ans=ctx.Queue()
 free,total=torch.cuda.mem_get_info()
 cap=(free/total-.2)/4
 assert cap>.04
 tick=time.time()
 procs=[ctx.Process(target=worker,args=(q,ans,G,section=='test',cap)) for _ in range(4)]
 for p in procs:p.start()
 result={}
 try:
  def receive():
   while time.time()<stop:
    try:msg=ans.get(timeout=2)
    except queue.Empty:
     if any(not w.is_alive() for w in procs):raise RuntimeError('worker exited')
     continue
    if msg[0]=='error':raise RuntimeError(msg[1])
    return msg
   raise TimeoutError('sampling reserve')
  for _ in procs:assert receive()[0]=='ready'
  for ids,seeds,name,arm,tag,ckpt,cache in specs:
   dest=O/'samples'/name;dest.mkdir(parents=True,exist_ok=True)
   if tag!='C0':assert ckpt and Path(ckpt).exists()
   lock(dest/'version.json',dict(model=tag,sha=digest(ckpt or ck),protocol=version,arm=arm,batch=4))
   jobs=jobs_for(ids,seeds,listed(O/(section+'_manifest.csv')))
   # Always reproduce the whole original batch for any incomplete pack.
   batches=[jobs[j:j+4] for j in range(0,len(jobs),4)]
   todo=[pack for pack in batches if not all((dest/(pkey(*j)+'.json')).exists() for j in pack)]
   n=sum(map(len,todo));start=time.time();done=0;err=0;peak=0
   for pack in todo:q.put((pack,dest,arm,tag,ckpt,cache))
   pids=[p.pid for p in procs]
   progress(name,worker_pids=pids,planned=len(jobs),done=len(jobs)-n,eta_s=None)
   while done<n:
    _,m,bad,seconds,reserved=receive()
    done+=m;err+=bad;peak=max(peak,reserved)
    elapsed=time.time()-start
    if done%20==0 or done==n or done<=8:
     progress(name,planned=len(jobs),done=len(jobs)-n+done,elapsed_s=round(elapsed,1),eta_s=round(elapsed*(n-done)/done),errors_new=err,last_batch_s=round(seconds,2))
   data=[getrow(dest,j) for j in jobs]
   export(dest/'results.csv',data)
   if n:
    report=dict(group=name,wall_s=time.time()-start,n=n,batch=4,workers=pids,errors=err,peak_worker_MiB=peak//2**20)
    with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(report),file=f)
   result[name]=data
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
  print('sampling wall',time.time()-tick,flush=True)
 return result
def ids_for(split,n=None):
 return [r['id'] for r in proto['samples'] if r['split']==split][:n]
def collect():
 specs=[(ids_for('train'),proto['train_seeds'],'train_C0','DYNAMIC','C0',None,True)]
 specs.extend([(ids_for('dev',32),proto['eval_seeds'][:1],'mini_C0','DYNAMIC','C0',None,True),
    (ids_for('dev',64),proto['eval_seeds'],'dev0_C0','DYNAMIC','C0',None,False)])
 if any(not (O/'samples'/t[2]/'results.csv').exists() for t in specs):sweep(specs,deadline-3600)
 progress('replay_collected',worker_pids=[])
if __name__=='__main__':collect()
