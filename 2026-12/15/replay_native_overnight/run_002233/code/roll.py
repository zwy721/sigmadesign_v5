"""Native replay runner. No reference graph or pose enters a motion or selection."""
from trajectory import PathState,joint_chunks
from move import *
import move
from device import verify_gpu
from data import O,D,dump,digest,readj,lock,progress,export,listed,side,logdecision,deadline
import traceback,io,shutil,multiprocessing as mp,queue,random
import assess
from contextlib import contextmanager
proto=readj(O/'PROTOCOL.json')
version=digest(O/'PROTOCOL.json')
grid=proto['calibration']
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_suffix('.inflight'+str(os.getpid()));torch.save(v,q);q.replace(p)
def saved(p):return torch.load(p,weights_only=True,map_location='cpu')
def index(section):
 entries=listed(O/(section+'_manifest.csv'))
 # Map only immutable sampler inputs. Labels live outside these objects.
 c.archive=O;c.sample.cache_clear()
 c.rows.update({int(r['id']):{k:r[k] for k in ('input_sha','split','N','parent','nodes','pairs','options')} for r in entries})
 return entries
def setup_gpu(reg=False,test=False):
 free,total=verify_gpu()
 assert os.environ['CUDA_VISIBLE_DEVICES']==proto['allocation']['uuid']
 assert free>total*.2
 assert ts.tolist()==proto['time'] and ns.tolist()==proto['noise'] and (ts[:-1]-ts[1:]).tolist()==proto['dt']
 assert SCALE==proto['scale']
 if not reg:index('test' if test else 'train')
 setup('cuda:0')
 assert not c.enc.training and not c.dec.training
 print('worker',os.getpid(),str(c.dev),c.enc.width,flush=True)
def phase(k):
 return next(j for j,(a,b) in enumerate(grid['phases']) if a<=k<=b)
def pkey(i,seed):return f'{i}_{seed}'
def frame_sig(s,T,R,k,seed):
 return side((version,rows[s.i]['input_sha'],s.keys,hash_t(T,R,ts[k]),rng(s.i,seed,k,'connection_frame'),SCALE))
def validate(s,T,R):
 assert torch.isfinite(T).all() and torch.isfinite(R).all()
 err=max((R.mT@R-torch.eye(3)).abs().max().item(),(torch.linalg.det(R)-1).abs().max().item())
 assert err<1.e-3,('SO(3)',err)
 X=rigid(s.l.q,s.f,T,R)
 assert torch.isfinite(X).all()
 q=((X-SCALE*T[s.f]).unsqueeze(1)@R[s.f]).squeeze(1)
 assert torch.allclose(q,s.l.q,atol=.002,rtol=.001),'local geometry changed'
 return X,err
def reconstruct(s,frame,seed):
 T,R,k=frame['T'],frame['R'],frame['k']
 assert frame['sig']==frame_sig(s,T,R,k,seed) and frame['t']==float(ts[k])
 ob=place(s.l,s.pk,R,SCALE*T,ts[k])
 control=pose(s,T,R,k)
 assert torch.equal(ob.core_pos,control.core_pos) and torch.equal(ob.tips,control.tips)
 for key in ['ref_pos','x','edge_entity','edge_index','frag_idx_map','mask']:
  assert torch.equal(ob.graph[key],control.graph[key]),key
 return ob
def roundtrip(t,k):
 s=sample(t.i)
 f=dict(T=t.T,R=t.R,k=k,t=float(ts[k]),sig=frame_sig(s,t.T,t.R,k,t.seed))
 buf=io.BytesIO();torch.save(f,buf);buf.seek(0)
 ob=reconstruct(s,saved(buf),t.seed)
 assert torch.equal(ob.core_pos,rigid(t.h.q,t.h.f,t.T,t.R)[:len(s.f)])
 assert torch.allclose((ob.core_pos/SCALE)*SCALE,ob.core_pos,atol=2.e-6)
 assert (ob.pocket_pos-s.pk.xyz).abs().max()==0
 assert float(norm(s.pk.xyz.mean(0)))<.01 or float(norm(s.p.mean(0)))<.5
 return f['sig']
def tensors(x):
 if torch.is_tensor(x):return x.detach().cpu().clone()
 if isinstance(x,dict):return {k:tensors(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [tensors(v) for v in x]
 return x
def snapshot_failure(paths,k,what,debug):
 # Preserve the exact co-batch, including RNG streams and the pre-update state.
 if (O/'STOP.json').exists():return
 dest=O/'incidents'/f'{time.time_ns()}_{os.getpid()}'
 dest.mkdir(parents=True,exist_ok=True)
 records=[]
 for t in paths:
  s=sample(t.i)
  records.append(dict(i=t.i,seed=t.seed,mode=t.arm,version=version,model=t.model,keys=s.keys,T=t.T,R=t.R,k=k,
        next_pose=getattr(t,'pending',None),graph=t.h.sel if t.h else {},attempt=getattr(t,'attempt',{}),previous=getattr(t,'prev',{}),
        target=t.h.target if t.h else None,mask=t.h.g.mask if t.h else None,stream={u:rng(t.i,t.seed,k,u) for u in ['native_frame','connection_frame','reverse']},
        trace=t.trace,frames=t.frames))
 atomic(dest/'failure.pt',dict(jobs=records,what=what,debug=tensors(debug),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
 dump(O/'STOP.json',dict(when=time.time(),step=k,path=str(dest),reason=what,model=paths[0].model,jobs=[t.key() for t in paths]))
def instrument(pack,k,raw):
 d=c.d
 f0,m0,v0=d._compute_forces,d._compute_scores,d.diffuser.reverse
 calls=[]
 def force(*a,**kw):
  y,z=f0(*a,**kw);raw['force']=y
  return y,z
 def scores(state,update,times):
  raw['updates']=update
  sc=m0(state,update,times)
  raw['tscore']=sc['pred_T_score'];raw['rscore']=sc['pred_R_score']
  return sc
 def rev(T,R,st,sr,t,dt,noise_scale):
  j=len(calls);p=pack[j];calls.append(j)
  assert torch.initial_seed()==rng(p.i,p.seed,k,'reverse')
  if j==0:
   assert torch.equal(torch.stack([t,dt,noise_scale]).cpu(),torch.stack([ts[k],ts[k]-ts[k+1],ns[k]]))
  result=v0(T,R,st,sr,t,dt,noise_scale=noise_scale)
  if p.reg:
   # Independent R3 Euler check. Regenerate the translation draw privately.
   gen=torch.Generator(device=T.device).manual_seed(rng(p.i,p.seed,k,'reverse'))
   z=torch.randn(T.shape,generator=gen,device=T.device)
   beta=d.diffuser._r3_diffuser.beta_t(t.view(-1))
   expected=T+(.5*T+st)*beta*dt-z*noise_scale*(beta*dt).sqrt()
   assert torch.allclose(result[0],expected,atol=5e-6,rtol=1e-5),'R3 Euler'
  return result
 with patch.object(d,'_compute_forces',force),patch.object(d,'_compute_scores',scores),patch.object(d.diffuser,'reverse',rev):
  ans,_=advance(pack,k)
 assert len(calls)==len(pack)
 for obj,res in zip(pack,ans):obj.pending=res
 part=[len(x.T) for x in pack]
 mass=[int(x.h.mass.sum()) for x in pack]
 values=dict(force=raw['force'],Tscore=raw['tscore'],Rscore=raw['rscore'],omega=raw['updates']['omega'],accel=raw['updates']['total_force'])
 pieces={}
 for name,tensor in values.items():
  pieces[name]=torch.linalg.vector_norm(tensor.flatten(1),dim=1).cpu().split(mass if name=='force' else part)
 for j,t in enumerate(pack):
  t.norms={key:float(v[j].max()) for key,v in pieces.items()}
  assert all(math.isfinite(x) for x in t.norms.values()),t.norms
 return ans
def motion_log(t,k,U,V,G):
 s=sample(t.i);T,R=t.T,t.R
 a=rigid(s.l.q,s.f,T,R)
 b,err=validate(s,U,V)
 radial=norm(U*SCALE-s.center)
 theta=torch.acos((((R.mT@V).diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1))
 jump=norm(U-T)*SCALE
 dist=torch.cdist(b,s.p,compute_mode='donot_use_mm_for_euclid_dist').amin(1)
 atomrad=norm(b-s.center)
 info=dict(k=k,t=float(ts[k]),dt=float(ts[k]-ts[k+1]),noise=float(ns[k]),reverse=rng(t.i,t.seed,k,'reverse'),
     centroid_step_A=float(jump.max()),atom_step_A=float(norm(a-b).max()),COM_steps_A=jump.tolist(),
     rotation_rad=theta.tolist(),max_radius_A=float(radial.max()),COM_radius_A=radial.tolist(),
     atom_radius_A=float(atomrad.max()),atom_nearest_pocket_max_A=float(dist.max()),atom_nearest_pocket_min_A=float(dist.min()),
     COM_nearest_pocket_A=torch.cdist(U*SCALE,s.p,compute_mode='donot_use_mm_for_euclid_dist').amin(1).tolist(),
     ortho_det_max=err,edges=len(t.h.sel),dummy=t.h.stats['dummy_active'],condition=t.h.stats['condition_hash'],
     reset_A=0.,switches=t.switches if t.fresh else 0,refresh=t.fresh,
     pre=hash_t(T,R),post=hash_t(U,V),**t.norms)
 if t.fresh:info['graph']=t.h.sel.copy()
 assert len(t.trace)==t.nfe==k
 if k:assert t.trace[-1]['post']==info['pre']
 t.trace.append(info)
 j=phase(k)
 alarm=[]
 if G is not None:
  lim=G['stages'][j]
  info['warnings']=[key for key in grid['metrics'] if info[key]>lim['warning'][key]]
  alarm=[key for key in grid['metrics'] if info[key]>lim['severe'][key]]
  if k>=3:
   seq=np.asarray([x['COM_radius_A'] for x in t.trace[-4:]])
   if ((np.diff(seq,axis=0)>0).all(0)&(seq[1:]>lim['warning']['max_radius_A']).all(0)&((seq[-1]-seq[0])>4)).any():alarm.append('persistent_outward')
 else:
  alarm=[key for key,val in zip(grid['metrics'],grid['screen_caps'][j]) if info[key]>val]
 if alarm:raise FloatingPointError(('guard',t.i,t.seed,k,alarm))
def provisional(t,k,v):
 s=sample(t.i)
 p,z=v;sel,detail=select(s,v)
 t.prev=t.h.sel.copy() if t.h else {}
 t.attempt=sel
 t.switches=sum(t.prev[e]!=sel[e] for e in set(t.prev)&sel.keys())
 t.decisions[k]=dict(graph=sel,weak=detail['weak_edges'],status=detail['status'],components=detail['components'],nodes=detail['search_nodes'],witness=detail['joint_patterns'])
 before=pose(s,t.T,t.R,k).core_pos
 key=hash_t(t.T,t.R)
 try:
  h=build(s,sel)
 except (Chem.rdchem.MolSanitizeException,ValueError,RuntimeError) as exc:
  # A known chemical construction failure is scored as such. Assertion, mapping,
  # CUDA and nonfinite failures are never converted into chemical failures.
  if not isinstance(exc,Chem.rdchem.MolSanitizeException):raise
  t.status='condition_error';t.error=traceback.format_exc()
  return
 assert hash_t(t.T,t.R)==key and torch.equal(before,rigid(h.q,h.f,t.T,t.R)[:len(before)])
 assert torch.equal(h.q[:len(before)],s.l.q)
 t.h=h
 if t.reg:roundtrip(t,k)
def logits(v):
 return dict(diff=torch.from_numpy(v[0]).clone(),z=torch.from_numpy(np.concatenate(v[1])).clone() if v[1] else torch.empty(0))
def read_head(tasks,k,replay):
 if not tasks:return
 obs=[pose(sample(t.i),t.T,t.R,k) for t in tasks]
 got=connector_features(obs,[rng(t.i,t.seed,k,'connection_frame') for t in tasks],k)
 for t,o,(_,h) in zip(tasks,obs,got):
  s=sample(t.i)
  if replay and k in cfg['refresh_steps'][1:]:
   # Pre-refresh state and features in the real-atom-only view.
   f=dict(T=t.T.clone(),R=t.R.clone(),k=k,t=float(ts[k]),sig=frame_sig(s,t.T,t.R,k,t.seed),h=h.detach().cpu().clone(),old=t.h.sel.copy())
   reconstruct(s,f,t.seed)
   t.frames.append(f)
  v=heads(s,o,h)
  t.heads+=int(len(s.atoms)>0)
  if k==17:t.logits=logits(v)
  else:provisional(t,k,v)
@torch.no_grad()
def simulate(jobs,arm,model,G,save_frames,reg=False,verify=False):
 paths=[];debug={}
 for i,seed in jobs:
  T,R=start(i,seed);s=sample(i)
  t=PathState(i,seed,arm,T,R,hash_t(T,R))
  t.model=model;t.reg=reg;t.decisions={};t.switches=0;t.initial_radius=norm(T*SCALE-s.center).tolist()
  t.T0=T.clone();t.R0=R.clone()
  paths.append(t)
 k=0
 try:
  for t in paths:validate(sample(t.i),t.T,t.R)
  for k in range(18):
   debug={}
   if (O/'STOP.json').exists() and not reg:raise InterruptedError('other worker stopped')
   alive=[t for t in paths if not t.error]
   if not alive:break
   refresh=k==0 or (arm=='DYNAMIC' and k in cfg['refresh_steps'])
   for t in alive:t.fresh=refresh
   if refresh or k==17:read_head(alive,k,save_frames)
   if k==17:break
   alive=[t for t in alive if not t.error]
   for chunk in joint_chunks([[t] for t in alive],4):
    pack=[g[0] for g in chunk]
    previous=[hash_t(t.T,t.R) for t in pack]
    if verify:
     original,_=advance(pack,k)
    results=instrument(pack,k,debug)
    for j,(t,(U,V)) in enumerate(zip(pack,results)):
     assert previous[j]==hash_t(t.T,t.R)
     if verify:assert torch.equal(original[j][0],U) and torch.equal(original[j][1],V)
     motion_log(t,k,U,V,G)
     t.nfe+=1;t.T=U.clone();t.R=V.clone();t.pending=None
  return paths
 except (torch.cuda.OutOfMemoryError,InterruptedError):raise
 except Exception:
  snapshot_failure(paths,k,traceback.format_exc(),debug)
  raise
def calibrate(paths):
 g=dict(protocol=version,formula=grid,unit='angstrom',reference='C0 paired regression, screen before fit',rationale='floors protect against near-zero final dt and against overreacting to rare valid rotations. Per-step maximum over all fragments. Noise sd is the per-axis R3 innovation. No adjustment of terminal criteria.',stages=[])
 for j,(first,last) in enumerate(grid['phases']):
  a=[v for t in paths for v in t.trace if first<=v['k']<=last]
  sd=[float(SCALE*ns[k]*(c.d.diffuser._r3_diffuser.beta_t(ts[k])*(ts[k]-ts[k+1])).sqrt()) for k in range(first,last+1)]
  phaseinfo=dict(k=[first,last],samples=len(a),step_noise_sd_A=sd,p99={},maxima={},warning={},severe={})
  for col,key in enumerate(grid['metrics']):
   vals=[x[key] for x in a]
   q=float(np.quantile(vals,.99));highest=max(vals)
   phaseinfo['p99'][key]=q;phaseinfo['maxima'][key]=highest
   phaseinfo['warning'][key]=max(grid['warning_floors'][j][col],q*1.35,4*max(sd))
   phaseinfo['severe'][key]=max(grid['severe_floors'][j][col],q*2,highest*1.15,6*max(sd))
   if phaseinfo['severe'][key]>grid['screen_caps'][j][col]:
    # Hard upper bound dominates extrapolation, never an observed breach.
    assert highest<grid['screen_caps'][j][col]
    phaseinfo['severe'][key]=grid['screen_caps'][j][col]
  g['stages'].append(phaseinfo)
 return g
def regress():
 progress('C0_geometry_regression')
 setup_gpu(reg=True)
 trials=[];paths=[];root=O/'checks'
 jobs=[(i,s) for i in proto['regression_ids'] for s in proto['regression_seeds']]
 for st in range(0,len(jobs),4):
  pair={}
  for arm in ['FIXED','DYNAMIC']:
   group=simulate(jobs[st:st+4],arm,'C0',None,True,True,verify=st==0)
   for t in group:
    data=readj(D.parent/'template_only_native_ablation'/'shards'/f'{t.i:03d}_{t.seed}.json')
    old=next(x for x in data['results'] if x['arm']=='PRED_'+arm)
    assert old['initial_sha']==t.init
    a=dict(id=t.i,seed=t.seed,arm=arm,N=len(t.T),status=t.status,nfe=t.nfe,init=t.init,decisions=t.decisions,trace=t.trace,old_nfe=old['NFE'],old_status=old['status'],old_terminal_identical=old.get('terminal_sha')==hash_t(t.T,t.R) if not t.error else None)
    if arm=='FIXED':pair[t.key()]=t
    else:
     prev=pair[t.key()]
     assert prev.init==t.init and t.decisions[0]['graph']==prev.decisions[0]['graph']
     assert [e['post'] for e in t.trace[:2]]==[e['post'] for e in prev.trace[:2]]
    if not t.error:assert t.nfe==17
    trials.append(a);paths.append(t)
  dump(root/'regression.json',trials)
  print('regression',len(paths),Counter(t.status for t in paths),flush=True)
 G=calibrate(paths)
 lock(O/'GEOMETRY_GUARDS.json',G)
 lock(root/'regression_pass.json',dict(ok=True,no_force_change_check='same backend uninstrumented original move.advance vs wrapped, first four jobs, two arms, every step',source=digest(O/'code/roll.py'),guards=digest(O/'GEOMETRY_GUARDS.json'),jobs=len(paths),
  completed=sum(not t.error for t in paths),events=sum(t.nfe for t in paths),cross_batch_changes=sum(a['old_terminal_identical'] is False for a in trials),
  identical_prior=True,frame_roundtrip=True,zero_reset=True,r3_euler=True))
 logdecision('原生回归通过，冻结分期位移和累计外移防护。按原生切片报错策略记 condition_error。')
 progress('regression_passed',regression=len(paths))
if __name__=='__main__' and sys.argv[1]=='regress':regress()
