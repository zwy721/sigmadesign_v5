"""Locked off-policy correction test on identical C0 and matched marginal inputs."""
from learn import *
def path_for(recipe,branch,step):
 return O/'models'/recipe['name']/f'{branch}_{step:05d}.pt'
def code_for(recipe,branch,step):return f"{recipe['name']}_{branch}_{step:05d}"
def stages(n):
 assert n in (64,128)
 return [(f'dev{j}',ids_for('dev')[j*64:(j+1)*64]) for j in range(n//64)]
def state_score(s,ob,h,old):
 raw=heads(s,ob,h)
 sel,num,above=assess.final(s,logits(raw))
 truth=int(label_index()[s.i]['truth'])
 y,K=supervision(s.l,labels(s.i)['targets'])
 pos=set((y>0).nonzero().flatten().tolist())
 chosen=set(sel);tp=len(chosen&pos)
 score,match=[],0
 for e,v in K.items():
  if e in sel and v.mask[sel[e]]:match+=1
  if len(v.mask)>1:score.append(float(v.loss(torch.from_numpy(raw[1][e]))))
 # Same graph-wide automorphism as terminal assessment.
 stats=assess.compare(s,sel,{'valid':0,'connected':0,'success':0})
 assert stats['tp']==tp and stats['truth']==truth
 try:options(s,sel);legal=True
 except (AssertionError,StopIteration):legal=False
 return dict(truth=truth,supported=len(pos),tp=tp,fp=len(chosen)-tp,fn=truth-tp,pred=len(chosen),exact=stats['exact_sym'],
             corrected=len(pos&chosen-old),removed=len(old-chosen-pos),lost=len(old&pos-chosen),
             new_fp=len(chosen-old-pos),kept=len(pos&old&chosen),limited=num,
             compatible=int(legal and bool(chosen)),nonempty=int(bool(chosen)),full_reference_templates=int(legal and match==truth==len(sel)),
             matched_templates=match,template_edges=len(K),template_loss=float(np.mean(score)) if score else None,
             pred_graph=json.dumps(sel,sort_keys=True),positive=sorted(pos))
@torch.no_grad()
def offline_job(folder,i,seed,models,root):
 t=record(i,seed,folder+'_C0');s=sample(i)
 records=[]
 for j in range(0,len(t['frames']),4):
  block=t['frames'][j:j+4]
  for name,which in [('replay',0),('noise',1)]:
   data=reads([(i,seed,f,which) for f in block])
   for f,(obs,h,sig) in zip(block,data):
    k=f['k']
    for m in models:
     c.dec=models[m]
     old=set(f['old']) if name=='replay' else set()
     score=state_score(s,obs,h,old)
     records.append(dict(id=i,parent=rows[i]['parent'],seed=seed,k=k,t=f['t'],domain=name,sig=sig,branch=m,**score))
 dump(root/(pkey(i,seed)+'.json'),dict(status=t['status'],frames=len(t['frames']),records=records))
def off_worker(q,answer,modelspec,root,cap):
 try:
  torch.cuda.set_per_process_memory_fraction(cap)
  setup_gpu()
  models={'C0':c.dec}
  for a,p in modelspec.items():
   m=copy.deepcopy(c.dec);m.load_state_dict(saved(p)['decoder']);models[a]=m.eval()
  while True:
   job=q.get()
   if job is None:break
   offline_job(*job,models,root)
   answer.put(('ok',job))
 except Exception:answer.put(('error',traceback.format_exc()))
def run_offline(recipe,step,n,until):
 root=O/'offline'/code_for(recipe,'pair',step);root.mkdir(parents=True,exist_ok=True)
 models={a:path_for(recipe,a,step) for a in 'AB'}
 lock(root/'locked.json',dict(checkpoints={a:digest(p) for a,p in models.items()},code=digest(__file__),version=version))
 jobs=[(tag,i,sd) for tag,ids in stages(n) for i in ids for sd in proto['eval_seeds']]
 def of(job):return root/(pkey(*job[1:])+'.json')
 todo=[j for j in jobs if not of(j).exists()]
 if todo:
  t0=time.time()
  free,total=verify_gpu()
  ctx=mp.get_context('spawn');q=ctx.Queue();answer=ctx.Queue()
  cap=(free/total-.20)/4
  assert cap>.04
  workers=[ctx.Process(target=off_worker,args=(q,answer,models,root,cap)) for _ in range(4)]
  for w in workers:w.start()
  try:
   for job in todo:q.put(job)
   done=0
   while done<len(todo):
    if time.time()>=until:raise TimeoutError('offline budget')
    try:kind,val=answer.get(timeout=2)
    except queue.Empty:
     if any(not w.is_alive() for w in workers):raise RuntimeError('offline worker stopped')
     continue
    if kind=='error':raise RuntimeError(val)
    done+=1
    if done==1 or done%20==0 or done==len(todo):
     progress('offline_'+root.name,worker_pids=[w.pid for w in workers],planned=len(jobs),done=len(jobs)-len(todo)+done,eta_s=round((time.time()-t0)*(len(todo)/done-1)))
   with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(dict(group='offline_'+root.name,n=len(todo),wall_s=time.time()-t0)),file=f)
  finally:
   q.cancel_join_thread()
   if sys.exc_info()[0] is None:
    for w in workers:q.put(None)
   else:
    for w in workers:
     if w.is_alive():w.terminate()
   for w in workers:
    w.join(15)
    if w.is_alive():w.terminate();w.join()
 batch=[];missing=0
 for job in jobs:
  obj=readj(of(job));missing+=8-obj['frames'];batch+=obj['records']
 assert len(batch)==6*(8*len(jobs)-missing)
 by=defaultdict(dict)
 for v in batch:by[v['id'],v['seed'],v['k'],v['domain']][v['branch']]=v
 for key,parts in by.items():
  assert set(parts)=={'A','B','C0'} and len({v['sig'] for v in parts.values()})==1
  def selected(v):return set(map(int,json.loads(v['pred_graph'])))
  base=selected(parts['C0']);truth=set(parts['C0']['positive'])
  for row in parts.values():
   y=selected(row)
   row.update(recover_vs_C0=len((y-base)&truth),remove_vs_C0=len(base-y-truth),delete_vs_C0=len((base-y)&truth),
      retain_vs_C0=len(y&base&truth),extra_fp_vs_C0=len(y-base-truth))
 export(root/f'frames_{n}.csv',batch)
 summary={}
 for name in ['replay','noise']:
  summary[name]={}
  for m in ['C0','A','B']:
   g=[r for r in batch if r['domain']==name and r['branch']==m]
   vals={k:sum(v[k] for v in g) for k in 'tp fp fn pred truth exact corrected removed lost kept new_fp compatible nonempty full_reference_templates matched_templates template_edges recover_vs_C0 remove_vs_C0 delete_vs_C0 retain_vs_C0 extra_fp_vs_C0'.split()}
   loss=[v['template_loss'] for v in g if v['template_loss'] is not None]
   vals.update(n=len(g),missing=missing,parents=len({r['parent'] for r in g}),template_loss=float(np.mean(loss)) if loss else None,
       f1=2*vals['tp']/max(1,vals['truth']+vals['pred']),precision=vals['tp']/max(1,vals['pred']),recall=vals['tp']/max(1,vals['truth']))
   summary[name][m]=vals
  # Clustered micro F1 differences. Recalculate the ratios after resampling.
  grouped=defaultdict(lambda:defaultdict(lambda:[0,0]))
  for v in batch:
   if v['domain']==name:
    a=grouped[int(v['parent'])][v['branch']];a[0]+=2*v['tp'];a[1]+=v['truth']+v['pred']
  ps=sorted(grouped)
  ix=np.random.default_rng(81271).integers(len(ps),size=(10000,len(ps)))
  def f(m):
   num,den=np.array([grouped[p][m] for p in ps])[ix].sum(1).T
   return num/np.maximum(den,1)
  summary[name]['B-A_ci_pp']=np.percentile(100*(f('B')-f('A')),[2.5,97.5]).tolist()
 dump(root/f'summary_{n}.json',summary)
 return summary
