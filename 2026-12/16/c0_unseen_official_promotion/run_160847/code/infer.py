from pathway import *
from tree_decode import forest_open,forest,assign,check,domain,groups
ORIG,TREE,OPEN,RW,OW=arms
origins={RW:TREE,OW:OPEN}
TRIG=TREE+'_TRIG';OT=OPEN+'_TRIG'
fixed={RW,OW}
floor=cfg['provisional']['join_logit_floor']
def provisional(t,k,v):
 s=sample(t.i)
 p,z=v
 t.prev=t.h.sel.copy() if t.h else {}
 before=pose(s,t.T,t.R,k).core_pos
 key=hash_t(t.T,t.R)
 banned=[];attempts=[]
 for a in range(4):
  scores=p.copy()
  scores[banned]=cfg['provisional']['join_logit_floor']-1
  sel,detail=select(s,(scores,z))
  assert not set(banned)&set(sel)
  t.attempt=sel
  t.switches=sum(t.prev[e]!=sel[e] for e in set(t.prev)&sel.keys())
  t.decisions[k]=dict(graph=sel,weak=detail['weak_edges'],status=detail['status'],components=detail['components'],nodes=detail['search_nodes'],witness=detail['joint_patterns'],attempts=attempts)
  attempt=dict(graph=sel,blocked=banned.copy(),status='ok')
  attempts.append(attempt)
  try:
   h=build(s,sel)
  except Chem.rdchem.MolSanitizeException as exc:
   kind,arom,chem=aryl(s,sel)
   if kind=='unclassified':raise
   attempt.update(status=kind,aromatic=arom,whole=chem,error=str(exc))
   if kind=='native_aromatic' and a<3:
    banned.append(min(arom,key=lambda e:(float(p[e]),-e)))
    continue
   t.status='condition_error';t.error=traceback.format_exc()
   return
  break
 assert hash_t(t.T,t.R)==key and torch.equal(before,rigid(h.q,h.f,t.T,t.R)[:len(before)])
 assert torch.equal(h.q[:len(before)],s.l.q)
 t.h=h
 if t.reg:roundtrip(t,k)
def prior(i,sd,write):
 s=sample(i);p=O/'prior'/(pkey(i,sd)+'.pt')
 if write and not p.exists():
  T,R=start(i,sd);x,_=validate(s,T,R)
  atomic(p,dict(i=i,seed=sd,T=T,R=R,core_A=x,keys=s.keys,fragments=s.f,signature=hash_t(T,R,x),protocol=version))
 v=saved(p);T,R=v['T'],v['R']
 assert v['protocol']==version and v['i']==i and v['seed']==sd and v['keys']==s.keys and torch.equal(v['fragments'],s.f)
 x,_=validate(s,T,R)
 assert torch.equal(x,v['core_A']) and hash_t(T,R,x)==v['signature']
 return T,R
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
  else:sel=(forest_open if t.arm==OPEN else forest)(s,v,thresh,banned)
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
 else:
  t.h=h;validate_graph(t,k)
  if t.reg:roundtrip(t,k)
 assert pre==hash_t(t.T,t.R) and torch.equal(x,rigid(h.q,h.f,t.T,t.R)[:len(s.f)])

def finish(t):
 s=sample(t.i);r=rows[t.i];a=t.arm;g=spec(a)
 row=dict(id=t.i,complex=int(r['complex']),parent=int(r['parent']),seed=t.seed,N=s.n,stratum=r['stratum'],arm=a,
    status=t.status,error=t.error.splitlines()[-1] if t.error else '',init=t.init,steps=t.nfe,heads=t.heads,complete=int(not t.error),
    success=0,physical=0,warnings=sum(bool(v['warnings']) for v in t.trace),locked_checks=t.locked_checks,
    locked_hash=getattr(t,'lock_hash',''),start_jump_A=t.jump,buildable=0,eligible=0,
    fallbacks=len(t.fallbacks) if a!=ORIG else sum(len(d.get('attempts',[]))-1 for d in t.decisions.values()))
 result=dict(protocol=version,row=row,steps=t.trace,decisions=t.decisions,engineering=t.check,fallbacks=t.fallbacks)
 if t.error:return result
 assert t.nfe==17-t.start and t.heads==len(g['refresh'])+1
 sel=t.output;last=t.h.sel
 if a in fixed:assert t.locked_checks==9 and set(sel)==set(last)==set(t.lock)
 ob=pose(s,t.T,t.R,17)
 assert torch.equal(ob.core_pos,validate(s,t.T,t.R)[0])
 q=rawscore(s,t,sel,ob)
 b,reason=source_build(s,sel) if a==ORIG else (t.out_h,'ok')
 row.update(q)
 row.update(output=json.dumps(sel),output_hash=graph_id(sel),buildable=int(b is not None),build_result=reason,eligible=int(b is not None and q['connected']),terminal=hash_t(t.T,t.R),core_sha=hash_t(ob.core_pos),cycles=len(sel)+q['components']-s.n,last_success=rawscore(s,t,last,ob)['success'])
 if a!=ORIG:assert row['cycles']==0
 atomic(loc(a,*t.key()).with_suffix('.pt'),dict(protocol=version,id=t.i,seed=t.seed,T=t.T,R=t.R,core_A=ob.core_pos,output=sel,last=last))
 return result

@torch.no_grad()
def simulate(jobs,arm,reg):
 activate(arm);sch=spec(arm);tasks=[];k=sch['start'];debug={}
 try:
  for i,sd in jobs:
   T,R=prior(i,sd,arm==ORIG)
   t=PathState(i,sd,arm,T,R,hash_t(T,R))
   t.model='C0';t.reg=reg;t.decisions={};t.switches=0;t.locked_checks=0;t.check=[];t.start=k;t.jump=0.
   t.packed=0;t.enc_batches=0;t.fresh=False;t.fallbacks=[]
   tasks.append(t)
   if arm in fixed:
    p=loc(origins[arm],i,sd);row=readj(p)['row']
    assert row['init']==t.init
    if not row['eligible']:
     reject(t,'source_disconnected' if row['complete'] else 'source_failure','ineligible first pass')
     continue
    v=saved(p.with_suffix('.pt'));s=sample(i)
    assert v['protocol']==version and (v['id'],v['seed'])==(i,sd)
    t.T,t.R=v['T'].clone(),v['R'].clone()
    t.init=hash_t(t.T,t.R)
    assert t.init==row['terminal'] and hash_t(v['core_A'])==row['core_sha']
    assert torch.equal(validate(s,t.T,t.R)[0],v['core_A'])
    check(s,v['output'])
    t.lock=sorted(v['output']);t.lock_hash=edgehash(s,t.lock)
    assert len(t.lock)==s.n-1 and components(s,t.lock)==1
  for k in range(sch['start'],18):
   if (O/'STOP.json').exists():raise InterruptedError('stop')
   active=[t for t in tasks if not t.error]
   if not active:break
   last=k==17
   for t in active:
    t.fresh=k in sch['refresh']
    if k==t.start:assert hash_t(t.T,t.R)==t.init
   if active[0].fresh or last:
    values=predict(active,k)
    for t,v in zip(active,values,strict=True):
     t.heads+=1
     if not np.isfinite(v[0]).all() or not all(np.isfinite(y).all() for y in v[1]):raise FloatingPointError('logits')
     if arm!=ORIG:refresh(t,v,k,last)
     elif last:t.output=dict(sorted(assess.final(sample(t.i),logits(v))[0].items()))
     else:
      provisional(t,k,v)
      if not t.error:validate_graph(t,k)
   if last:break
   alive=[t for t in tasks if not t.error]
   for t in alive:
    if k==t.start:assert hash_t(t.T,t.R)==t.init
    if arm in fixed:
     assert edgehash(sample(t.i),t.h.sel)==t.lock_hash
     t.locked_checks+=1
   for chunk in joint_chunks([[t] for t in alive],4):
    pack=[g[0] for g in chunk];debug={}
    before=[hash_t(t.T,t.R) for t in pack]
    nxt=instrument(pack,k,debug)
    for t,signature,(U,V) in zip(pack,before,nxt):
     assert signature==hash_t(t.T,t.R)
     motion_log(t,k,U,V,G)
     t.nfe+=1;t.T=U.clone();t.R=V.clone();t.pending=None
  return [finish(t) for t in tasks]
 except (torch.cuda.OutOfMemoryError,InterruptedError):raise
 except Exception:
  if tasks:snapshot_failure([t for t in tasks if not t.error] or tasks,k,traceback.format_exc(),debug)
  raise
