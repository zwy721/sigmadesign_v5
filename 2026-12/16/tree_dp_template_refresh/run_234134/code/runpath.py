from pathway import *
import pathway as basepath
from tree_decode import forest,assign,target_edges,capacity,check
from zero import refs
floor=cfg['provisional']['join_logit_floor']
def fixed_set(t):
 s=sample(t.i)
 if t.arm==C:
  src=readj(loc(B,t.i,t.seed))
  assert src['protocol']==version and src['row']['init']==t.init
  if not src['row']['complete']:return reject(t,'source_failed','T1 unavailable')
  if not src['row']['connected']:return reject(t,'source_disconnected','T1 disconnected')
  if not src['row']['buildable']:return reject(t,'source_unbuildable','T1 build failure')
  t.lock=sorted(map(int,src['output']))
 else:
  if t.reg:
   assert rows[t.i]['split']=='train'
   file=PREV/'labels'/f'{t.i}.pt';assert digest(file)==rows[t.i]['label_sha']
   record=saved(file);assert tuple(b['body'] for b in record['fragments'])==s.keys
   lookup={(s.l.ends[a],s.l.ends[b]):j for j,(a,b) in enumerate(s.l.pairs.tolist())}
   t.lock=sorted(lookup[tuple(map(tuple,b['ends']))] for b in record['targets']['bonds'])
  else:t.lock=target_edges(s,refs()[str(t.i)])
  if not capacity(s,t.lock):
   assert t.i==160195 and s.cap[24]==0
   return reject(t,'reference_capacity','atom 24 capacity 0')
 assert len(t.lock)==s.n-1 and components(s,t.lock)==1
 t.lock_hash=edgehash(s,t.lock)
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
  else:sel=forest(s,v,thresh,banned)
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
 old=t.h.sel if t.h else {}
 t.switches=sum(old[e]!=sel[e] for e in set(sel)&set(old))
 t.decisions[k]=dict(graph=sel,hash=edgehash(s,sel),changes=t.switches,components=components(s,sel),reset_A=0.)
 if last:
  t.output=sel;t.out_h=h
  if t.arm not in fixed:
   second,h2=choose(t,v,k,floor)
   if t.error:
    t.aux_error=t.error;t.error='';t.status='ok'
   else:
    assert set(sel)<=set(second)
    t.aux=second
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
 result=dict(protocol=version,row=row,steps=t.trace,decisions=t.decisions,engineering=t.check,output=None,fallbacks=t.fallbacks)
 if ok:
  end=basepath.schedule['terminal'];sel=t.output
  assert t.nfe==end and list(t.decisions)==basepath.schedule['refresh']+[end]
  assert t.heads==len(t.decisions)
  if t.arm in fixed:assert t.locked_checks==end and set(sel)==set(last)==set(t.lock)
  ob=pose(s,t.T,t.R,end)
  q=rawscore(s,t,sel,ob);old=rawscore(s,t,last,ob)
  if t.arm in fixed:assert old['physical']==q['physical'] and old['bond_lengths_A']==q['bond_lengths_A']
  row.update(q);row.update(terminal=hash_t(t.T,t.R),output_hash=graph_id(sel),buildable=1,eligible=q['connected'],output=json.dumps(sel),
      last_success=old['success'],last_physical=old['physical'],last_direction=old['ok_direction'],template_only_change=int(set(sel)==set(last) and sel!=last),endpoint_change=int(set(sel)!=set(last)),final_k=end,final_t=float(c.ts[end]))
  result['output']=sel
  if t.arm not in fixed:
   if t.aux is not None:
    aq=rawscore(s,t,t.aux,ob)
    result['T2']=dict(aq,output=json.dumps(t.aux),output_hash=graph_id(t.aux),eligible=aq['connected'],endpoint_change=int(set(t.aux)!=set(last)),template_only_change=int(set(t.aux)==set(last) and t.aux!=last))
   else:result['T2_error']=t.aux_error
  atomic(loc(t.arm,*t.key()).with_suffix('.pt'),dict(protocol=version,id=t.i,seed=t.seed,T=t.T,R=t.R,core_A=ob.core_pos,output=sel,last=last,T2=t.aux))
 return result
@torch.no_grad()
def simulate(jobs,arm,reg):
 activate(arm);sch=basepath.schedule
 tasks=[];k=0;debug={}
 try:
  for i,sd in jobs:
   T,R=prior(i,sd,False)
   t=PathState(i,sd,arm,T,R,hash_t(T,R))
   t.model='C0';t.reg=reg;t.decisions={};t.switches=0;t.locked_checks=0;t.check=[]
   t.packed=0;t.enc_batches=0;t.fresh=False;t.fallbacks=[];t.aux=None
   tasks.append(t)
   if arm in fixed:fixed_set(t)
  for k in range(len(c.ts)):
   if (O/'STOP.json').exists():raise InterruptedError('stop')
   active=[t for t in tasks if not t.error]
   if not active:break
   last=k==sch['terminal']
   for t in active:t.fresh=k in sch['refresh']
   if active[0].fresh or last:
    values=predict(active,k);active[0].enc_batches+=1
    for t,v in zip(active,values,strict=True):
     t.connector_nfe+=1;t.heads+=1
     refresh(t,v,k,last)
   if last:break
   alive=[t for t in tasks if not t.error]
   for t in alive:
    if arm in fixed:
     assert edgehash(sample(t.i),t.h.sel)==t.lock_hash
     t.locked_checks+=1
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
