from pathway import *
import pathway as basepath
from tree_decode import forest,assign,target_edges,capacity,check
from tree_decode import forest_open
from common_io import *
fixed=set(arms)-{"M1_MAIN","M2_MAIN"}
def select_bank(arm):
 import tree_decode
 if not hasattr(c,'banks'):
  c.banks=[c.layouts,c.Layouts(saved(O/'bodies_clean.pt'))]
  c.blocked=readj(O/'mask.json')
 which=int('M2' in arm)
 if c.layouts is not c.banks[which]:c.sample.cache_clear()
 c.layouts=c.banks[which]
 tree_decode.blocked=None if which else c.blocked
def verified_heads(tasks,k):
 # Compare unmodified and masked domains on the SAME observations and encoder activations.
 obs=[pose(sample(t.i),t.T,t.R,k) for t in tasks]
 features=connector_features(obs,[rng(t.i,t.seed,k,'connection_frame') for t in tasks],k)
 values=[]
 for t,ob,(_,h) in zip(tasks,obs,features):
  s=sample(t.i)
  import tree_decode as td
  td.domain(s)
  assert s.l is ob.layout
  captured=[]
  hook=c.dec.bond_head.register_forward_hook(lambda m,args,y:captured.append((args[0].detach().clone(),y.detach().clone())))
  try:
   orig=SimpleNamespace(**vars(s));del orig.treeproblem
   mask=td.blocked;td.blocked=None
   try:td.domain(orig);first=heads(orig,ob,h)
   finally:td.blocked=mask
   second=heads(s,ob,h)
  finally:hook.remove()
  assert len(captured)==4
  for (i,u),(j,v) in zip(captured[:2],captured[2:]):
   assert hash_t(i,u)==hash_t(j,v)
  assert np.array_equal(first[0],second[0])
  assert all(np.array_equal(a,b) for a,b in zip(first[1],second[1],strict=True))
  t.equal.append([k,hash_t(*(x for pair in captured[:2] for x in pair))])
  values.append(second)
 return values

floor=cfg['provisional']['join_logit_floor']
def edgehash(s,sel):
 return side([(e,*s.atoms[e].tolist(),'SINGLE') for e in sorted(sel)])
def choose(t,v,k,thresh):
 s=sample(t.i);banned=[]
 for _ in range(4):
  if t.arm in fixed:
   sel=assign(s,t.lock,v[1])
   if sel is None:
    reject(t,'infeasible','fixed endpoints not jointly representable')
    return None,None
   assert edgehash(s,sel)==t.lock_hash
  else:
   audit=[];tick=time.perf_counter()
   sel=forest_open(s,v,thresh,banned,audit)
   elapsed=(time.perf_counter()-tick)*1000
   t.audit.append(dict(k=k,banned=banned.copy(),reject=audit,ms=elapsed))
  t.attempt=sel
  check(s,sel)
  h,reason=source_build(s,sel)
  if h is not None:return sel,h
  if t.arm not in fixed and reason.startswith('native_aromatic') and len(banned)<3:
   arom=aryl(s,sel)[1]
   e=min(arom,key=lambda e:(float(v[0][e]),-e))
   banned.append(e);t.fallbacks.append([k,e]);continue
  reject(t,'condition_error',reason);return None,None
def refresh(t,v,k,last):
 s=sample(t.i);pre=hash_t(t.T,t.R);x=pose(s,t.T,t.R,k).core_pos.clone()
 sel,h=choose(t,v,k,0. if last else floor)
 if t.error:return
 old=t.h.sel if t.h else (t.source['output'] if t.source else {})
 t.switches=sum(old[e]!=sel[e] for e in set(sel)&set(old))
 t.decisions[k]=dict(graph=sel,hash=edgehash(s,sel),changes=t.switches,components=components(s,sel),reset_A=0.)
 if last:
  t.output=sel;t.out_h=h
 else:
  t.h=h
  validate_graph(t,k)
  if t.reg:roundtrip(t,k)
 assert pre==hash_t(t.T,t.R) and torch.equal(x,rigid(h.q,h.f,t.T,t.R)[:len(s.f)])
def finish(t):
 s=sample(t.i);r=rows[t.i];ok=int(not t.error);last=t.h.sel if t.h else {}
 row=dict(id=t.i,complex=int(r['complex']),parent=int(r['parent']),seed=t.seed,N=s.n,mono=int(r['mono']),panel=r['panel'],stratum=r['stratum'],arm=t.arm,
    status=t.status,error=t.error,init=t.init,steps=t.nfe,heads=t.heads,connector_nfe=t.connector_nfe,native_batches=t.packed,encoder_batches=t.enc_batches,
    complete=ok,success=0,physical=0,cycles=0,warnings=sum(bool(v['warnings']) for v in t.trace),locked_checks=t.locked_checks,
    changes=sum(a['changes'] for a in t.decisions.values()),fallbacks=len(t.fallbacks),last=json.dumps(last),locked_hash=getattr(t,'lock_hash',''))
 row.update(blocked=sum(len(x["reject"]) for x in t.audit),terminal_blocked=sum(len(x["reject"]) for x in t.audit if x["k"]==17),decode_ms=sum(x["ms"] for x in t.audit),start_jump_A=0.)
 result=dict(equal=t.equal,audit=t.audit,protocol=version,row=row,steps=t.trace,decisions=t.decisions,engineering=t.check,output=None,fallbacks=t.fallbacks)
 if ok:
  end=basepath.schedule['terminal'];sel=t.output
  assert t.nfe==end-t.start and list(t.decisions)==basepath.schedule['refresh']+[end]
  assert t.heads==len(t.decisions)
  if t.arm in fixed:assert t.locked_checks==end-t.start and set(sel)==set(last)==set(t.lock)
  ob=pose(s,t.T,t.R,end)
  q=rawscore(s,t,sel,ob);old=rawscore(s,t,last,ob)
  if t.arm in fixed:assert old['physical']==q['physical'] and old['bond_lengths_A']==q['bond_lengths_A']
  row.update(q);row.update(terminal=hash_t(t.T,t.R),output_hash=graph_id(sel),buildable=1,eligible=q['connected'],output=json.dumps(sel),
      last_success=old['success'],last_physical=old['physical'],last_direction=old['ok_direction'],template_only_change=int(set(sel)==set(last) and sel!=last),endpoint_change=int(set(sel)!=set(last)),final_k=end,final_t=float(c.ts[end]))
  if t.start==8:
   origin=rawscore(s,t,t.source['output'],ob)
   assert origin['physical']==q['physical']
   row['same_template_success']=origin['success']
  result['output']=sel
  atomic(loc(t.arm,*t.key()).with_suffix('.pt'),dict(protocol=version,id=t.i,seed=t.seed,T=t.T,R=t.R,core_A=ob.core_pos,output=sel,last=last,T2=t.aux))
 return result
@lru_cache(None)
def evidence(folder):
 assert digest(folder/'SAMPLES.sha256')==proto['archive'][str(folder/'SAMPLES.sha256')]
 return {f:h for h,f in (line.split('  ',1) for line in (folder/'SAMPLES.sha256').read_text().splitlines())}
def linked(arm,i,sd):
 base=ARCH.get(arm,O);p=Path('samples')/arm/pkey(i,sd)
 def loadfile(ext):
  path=p.with_suffix(ext)
  if base!=O:assert digest(base/path)==evidence(base)[str(path)],path
  return saved(base/path) if ext=='.pt' else readj(base/path)
 rec=loadfile('.json')
 assert rec['protocol']==(proto['archive'][str(base/'PROTOCOL.json')] if base!=O else version)
 r=rec['row']
 assert (r['id'],r['seed'],r['arm'])==(i,sd,arm)
 if not r['complete']:return rec,None
 v=loadfile('.pt');s=sample(i)
 assert v['protocol']==rec['protocol'] and hash_t(v['T'],v['R'])==r['terminal']
 assert torch.equal(validate(s,v['T'],v['R'])[0],v['core_A'])
 assert v['output']==assess.signature(json.loads(r['output']))
 check(s,v['output'])
 return rec,v
@lru_cache(None)
def reference():
 p=F/'checks/reference_endpoints.json'
 assert digest(p)==proto['reference_sha']
 return readj(p)
@lru_cache(None)
def gains():
 return readj(O/'checks/calibration.json')
def init_task(i,sd,arm,reg=False,unit=False):
 T,R=prior(i,sd,False);s=sample(i)
 start=spec(arm)['start'];source=None
 prior_sig=hash_t(T,R)
 if start:
  a=proto['sources'][arm]
  src,v=linked(a,i,sd)
  row=src['row']
  assert row['init']==prior_sig
  if row.get('eligible'):
   source=v
   T,R=source['T'].clone(),source['R'].clone()
   assert torch.equal(validate(s,T,R)[0],source['core_A'])
 t=PathState(i,sd,arm,T,R,hash_t(T,R))
 t.equal=[];t.model='C0';t.reg=reg;t.decisions={};t.switches=0;t.locked_checks=0;t.check=[]
 t.packed=0;t.enc_batches=0;t.fresh=False;t.fallbacks=[];t.aux=None
 t.audit=[];t.start=start;t.source=source
 if not unit:
  cfg=gains()
  t.gain=cfg['alpha']['L'] if arm in proto['repulsion'] else 0.
  t.cap=cfg['cap']
 if start:
  if source is None:
   reject(t,'source_disconnected' if row['complete'] else 'source_'+row['status'],'no connected first result')
   return t
  t.lock=sorted(source['output'])
 elif arm in ('R_M2_MAIN','R_M2_W2_MAIN'):
  t.lock=target_edges(s,reference()[str(i)])
  if not capacity(s,t.lock):
   assert i==160195 and s.cap[24]==0
   reject(t,'reference_capacity','atom 24 has no capacity');return t
 if arm in fixed:
  t.lock_hash=edgehash(s,t.lock)
  assert len(t.lock)==s.n-1 and components(s,t.lock)==1
 return t
@torch.no_grad()
def simulate(jobs,arm,reg):
 select_bank(arm);activate(arm);sch=basepath.schedule
 tasks=[];k=sch['start'];debug={}
 try:
  for i,sd in jobs:tasks.append(init_task(i,sd,arm,reg))

  for k in range(sch['start'],sch['terminal']+1):
   if (O/'STOP.json').exists():raise InterruptedError('stop')
   active=[t for t in tasks if not t.error]
   if not active:break
   if sch["start"]==8 and k==8:
    for t in active:
     assert torch.equal(t.T,t.source['T']) and torch.equal(t.R,t.source['R'])
     assert torch.equal(pose(sample(t.i),t.T,t.R,k).core_pos,t.source['core_A'])
   last=k==sch['terminal']
   for t in active:t.fresh=k in sch['refresh']
   if active[0].fresh or last:
    values=verified_heads(active,k) if arm.startswith("M1") else predict(active,k);active[0].enc_batches+=1
    for t,v in zip(active,values,strict=True):
     t.connector_nfe+=1;t.heads+=1
     refresh(t,v,k,last)
   if last:break
   alive=[t for t in tasks if not t.error]
   for t in alive:
    if arm in fixed:
     assert edgehash(sample(t.i),t.h.sel)==t.lock_hash
     t.locked_checks+=1
     if k==t.start:assert hash_t(t.T,t.R)==t.init
   for chunk in joint_chunks([[t] for t in alive],4):
    pack=[g[0] for g in chunk];debug={}
    pack[0].packed+=1
    before=[hash_t(t.T,t.R) for t in pack]
    nxt=instrument(pack,k,debug)
    for t,signature,(U,V) in zip(pack,before,nxt):
     assert signature==hash_t(t.T,t.R)
     motion_log(t,k,U,V,G)
     t.nfe+=1;t.T=U.clone();t.R=V.clone();t.pending=None
  return [finish(t) for t in tasks]
 except (torch.cuda.OutOfMemoryError,InterruptedError):raise
 except Exception:
  if tasks:snapshot_failure(tasks,k,traceback.format_exc(),debug)
  raise
