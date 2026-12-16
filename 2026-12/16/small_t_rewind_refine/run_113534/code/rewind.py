from archive import *
from tree_decode import assign
from trajectory import PathState
def edgehash(s,sel):
 return side([(e,*s.atoms[e].tolist(),'SINGLE') for e in sorted(sel)])
def forward(t,k):
 # The archive already uses native T. No additional scaling or centering.
 u=rng(t.i,t.seed,k,'rewind_forward')
 with torch.random.fork_rng(devices=[0]):
  torch.manual_seed(u)
  x=t.T.to(c.dev);y=t.R.to(c.dev);tm=c.ts[k].to(c.dev).expand(len(x))
  f=c.d.diffuser.forward_marginal(x,y,tm)
  if t.reg:
   z=torch.randn(x.shape,device=c.dev,generator=torch.Generator(device=c.dev).manual_seed(u))
   alpha=torch.exp(-c.d.diffuser._r3_diffuser.integrated_beta_t(tm)/2)
   assert torch.allclose(alpha[:,None]*x+torch.sqrt(1-alpha**2)[:,None]*z,f['T_t'],atol=1e-6)
  t.T=f['T_t'].float().cpu();t.R=f['R_t'].float().cpu()
  validate(sample(t.i),t.T,t.R)
 t.forward_seed=u
def refresh(t,v,k,last):
 s=sample(t.i);pre=hash_t(t.T,t.R);x=pose(s,t.T,t.R,k).core_pos.clone()
 sel=assign(s,t.lock,v[1])
 if sel is None:return reject(t,'infeasible','template infeasible')
 assert edgehash(s,sel)==t.lock_hash
 t.attempt=sel;h,reason=source_build(s,sel)
 if h is None:return reject(t,'condition_error',reason)
 assert pre==hash_t(t.T,t.R) and torch.equal(x,rigid(h.q,h.f,t.T,t.R)[:len(s.f)])
 old=t.h.sel if t.h else t.source['output']
 t.switches=sum(old[e]!=sel[e] for e in sel)
 t.decisions[k]=dict(graph=sel,hash=t.lock_hash,changes=t.switches,reset_A=0.)
 if last:t.output=sel
 else:
  t.h=h;validate_graph(t,k)
  if t.reg:roundtrip(t,k)
def finish(t):
 s=sample(t.i);r=rows[t.i];ok=int(not t.error);sch=spec(t.arm)
 row=dict(id=t.i,complex=int(r['complex']),parent=int(r['parent']),seed=t.seed,N=s.n,panel=r['panel'],stratum=r['stratum'],arm=t.arm,
    status=t.status,error=t.error,init=t.init,steps=t.nfe,heads=t.heads,complete=ok,success=0,physical=0,warnings=sum(bool(v['warnings']) for v in t.trace),
    source=t.source_hash,start=t.start,start_t=sch['time'][t.start],forward_seed=getattr(t,'forward_seed',None),
    start_jump_A=getattr(t,'jump',None),locked_hash=getattr(t,'lock_hash',None))
 if ok:
  end=sch['terminal'];sel=t.output
  assert t.nfe==end-t.start and list(t.decisions)==sch['refresh']+[end] and t.heads==len(t.decisions)
  ob=pose(s,t.T,t.R,end)
  q=rawscore(s,t,sel,ob)
  last=rawscore(s,t,t.h.sel,ob)
  original=rawscore(s,t,t.source['output'],ob)
  assert original['physical']==last['physical']==q['physical']
  assert q['connected'] and t.trace[-1]['post']==hash_t(t.T,t.R)
  dist=norm(t.T-t.source['T'])*SCALE
  row.update(q);row.update(terminal=hash_t(t.T,t.R),output_hash=graph_id(sel),output=json.dumps(sel),last=json.dumps(t.h.sel),
   last_success=last['success'],same_template_success=original['success'],last_direction=last['ok_direction'],switches=sum(x['changes'] for x in t.decisions.values()),
   changed_at_end=t.decisions[end]['changes'],com_sum_A=float(dist.sum()),com_max_A=float(dist.max()),com_mean_A=float(dist.mean()),
   com_path_A=sum(sum(x['COM_steps_A']) for x in t.trace),max_step_A=max(x['atom_step_A'] for x in t.trace),peak_radius_A=max(x['max_radius_A'] for x in t.trace))
  atomic(loc(t.arm,*t.key()).with_suffix('.pt'),dict(protocol=version,id=t.i,seed=t.seed,T=t.T,R=t.R,core_A=ob.core_pos,output=sel,last=t.h.sel))
 return dict(protocol=version,row=row,steps=t.trace,decisions=t.decisions,engineering=t.check)
@torch.no_grad()
def simulate(jobs,arm,reg):
 activate(arm);sch=spec(arm);k=sch['start'];tasks=[];debug={}
 try:
  for i,sd in jobs:
   r,v=load_base(sch['base'],i,sd)
   if arm=='BEST_RW_X2':
    src=loc(readj(O/'checks/gate.json')['winner'],i,sd)
    r=readj(src)['row']
    v=saved(src.with_suffix('.pt')) if r['complete'] else None
   T,R=(v['T'].clone(),v['R'].clone()) if v else (None,None)
   t=PathState(i,sd,arm,T,R,'')
   t.model='C0';t.reg=reg;t.decisions={};t.switches=0;t.check=[];t.start=k;t.source=v;t.source_hash=r.get('terminal','')
   tasks.append(t)
   if v is None or not r['connected']:
    reject(t,'source_disconnected' if v else r['status'],'unavailable or disconnected source');continue
   s=sample(i);t.lock=sorted(v['output']);t.lock_hash=edgehash(s,t.lock)
   assert hash_t(T,R)==t.source_hash and torch.equal(validate(s,T,R)[0],v['core_A'])
   assert len(t.lock)==s.n-1 and components(s,t.lock)==1
   if sch['forward']:forward(t,k)
   t.init=hash_t(t.T,t.R)
   t.jump=float(norm(validate(s,t.T,t.R)[0]-v['core_A']).max())
   if sch['forward']:assert t.jump>0 and t.init!=t.source_hash
   else:assert t.jump==0 and t.init==t.source_hash
  for k in range(sch['start'],sch['terminal']+1):
   if (O/'STOP.json').exists():raise InterruptedError('stop')
   active=[t for t in tasks if not t.error]
   if not active:break
   last=k==sch['terminal']
   for t in active:t.fresh=k in sch['refresh']
   if active[0].fresh or last:
    values=predict(active,k)
    for t,v in zip(active,values,strict=True):
     t.heads+=1;refresh(t,v,k,last)
   if last:break
   alive=[t for t in active if not t.error]
   for t in alive:
    assert edgehash(sample(t.i),t.h.sel)==t.lock_hash
    if k==t.start:
     assert hash_t(t.T,t.R)==t.init
     if not sch['forward']:
      assert torch.equal(t.T,t.source['T']) and torch.equal(t.R,t.source['R']) and torch.equal(pose(sample(t.i),t.T,t.R,k).core_pos,t.source['core_A'])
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
  if tasks:snapshot_failure(tasks,k,traceback.format_exc(),debug)
  raise
def gate():
 scores=[]
 for a in proto['eligible_x2']:
  ids=[(i,sd) for i in proto['first32']+proto['next96'] for sd in proto['seeds']]
  l=[readj(loc(a,*j))['row'] for j in ids]
  r=[readj(H/'samples'/spec(a)['origin']/(pkey(*j)+'.json'))['row'] for j in ids]
  d=list(pair(l,r,'all',a,['physical','ok_nonbond','success']))
  scores.extend(d)
 wins=[v for v in scores if v['metric']!='success' and v['pp']>=2 and v['lo95']>0]
 def key(t):return [t['net']]+[p['net'] for p in scores if p['comparison']==t['comparison'] and p['metric']!='ok_nonbond']
 best=max(wins,key=key)['comparison'] if wins else None
 dump(O/'checks/gate.json',dict(winner=best,results=scores))
 note('X2 门控按全分母五条无噪配对。'+('入选 '+best if best else '无一满足至少 2 个百分点且下界大于零，不启动。'))
 return best
