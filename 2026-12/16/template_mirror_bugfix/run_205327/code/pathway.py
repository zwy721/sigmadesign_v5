"""Native replay runner. No reference graph or pose enters a motion or selection."""
from trajectory import PathState,joint_chunks
from move import *
import move
from device import verify_gpu as unused
from common_io import *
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
def activate(arm):
 global schedule
 schedule=spec(arm)
 assert ts is move.ts is c.ts and ns is move.ns is c.ns
 # numpy views in hash_t make an existing torch storage non-resizable.
 # Bind the exact same new FP32 tensors in every imported sampler view.
 times,noise=(torch.tensor(schedule[x],dtype=torch.float32) for x in ('time','noise'))
 for mod in [c,move,assess,sys.modules['trajectory'],sys.modules['native'],sys.modules[__name__]]:
  mod.ts=times;mod.ns=noise
 assert ts is move.ts is c.ts and ns is move.ns is c.ns
 assert ts.tolist()==schedule['time'] and ns.tolist()==schedule['noise']
 assert (ts[:-1]-ts[1:]).tolist()==schedule['dt']
 assert SCALE==proto['scale']
def phase(k):
 return schedule['guard_phase'][k]
def pkey(i,seed):return f'{i}_{seed}'
def frame_sig(s,T,R,k,seed,model='C0'):
 return side((version,model,rows[s.i]['input_sha'],s.keys,hash_t(T,R,ts[k]),rng(s.i,seed,k,'connection_frame'),SCALE))
def validate(s,T,R):
 assert torch.isfinite(T).all() and torch.isfinite(R).all()
 err=max((R.mT@R-torch.eye(3)).abs().max().item(),(torch.linalg.det(R)-1).abs().max().item())
 assert err<1.e-3,('SO(3)',err)
 X=rigid(s.l.q,s.f,T,R)
 assert torch.isfinite(X).all()
 q=((X-SCALE*T[s.f]).unsqueeze(1)@R[s.f]).squeeze(1)
 assert float(norm(q-s.l.q).max())<.002,'local geometry changed'
 return X,err
def reconstruct(s,frame,seed):
 T,R,k=frame['T'],frame['R'],frame['k']
 assert frame['sig']==frame_sig(s,T,R,k,seed,frame.get('model','C0')) and frame['t']==float(ts[k])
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
 info=dict(**t.rep,local_error_A=float(norm(((b-SCALE*U[s.f]).unsqueeze(1)@V[s.f]).squeeze(1)-s.l.q).max()),k=k,guard_phase=phase(k),native_frame=rng(t.i,t.seed,k,'native_frame'),t=float(ts[k]),dt=float(ts[k]-ts[k+1]),noise=float(ns[k]),reverse=rng(t.i,t.seed,k,'reverse'),
     centroid_step_A=float(jump.max()),atom_step_A=float(norm(a-b).max()),COM_steps_A=jump.tolist(),
     rotation_rad=theta.tolist(),max_radius_A=float(radial.max()),COM_radius_A=radial.tolist(),
     atom_radius_A=float(atomrad.max()),atom_nearest_pocket_max_A=float(dist.max()),atom_nearest_pocket_min_A=float(dist.min()),
     COM_nearest_pocket_A=torch.cdist(U*SCALE,s.p,compute_mode='donot_use_mm_for_euclid_dist').amin(1).tolist(),
     ortho_det_max=err,edges=len(t.h.sel),dummy=t.h.stats['dummy_active'],condition=t.h.stats['condition_hash'],
     reset_A=0.,switches=t.switches if t.fresh else 0,refresh=t.fresh,
     pre=hash_t(T,R),post=hash_t(U,V),**t.norms)
 if t.fresh:info['graph']=t.h.sel.copy();info['stats']=t.h.stats
 assert len(t.trace)==t.nfe==k-t.start
 if t.trace:assert t.trace[-1]['post']==info['pre']
 t.trace.append(info)
 j=phase(k)
 alarm=[]
 if G is not None:
  lim=G['stages'][j]
  info['warnings']=[key for key in grid['metrics'] if info[key]>lim['warning'][key]]
  alarm=[key for key in grid['metrics'] if info[key]>lim['severe'][key]]
  if len(t.trace)>=4:
   seq=np.asarray([x['COM_radius_A'] for x in t.trace[-4:]])
   if ((np.diff(seq,axis=0)>0).all(0)&(seq[1:]>lim['warning']['max_radius_A']).all(0)&((seq[-1]-seq[0])>4)).any():alarm.append('persistent_outward')
 else:
  alarm=[key for key,val in zip(grid['metrics'],grid['screen_caps'][j]) if info[key]>val]
 if alarm:raise FloatingPointError(('guard',t.i,t.seed,k,alarm))
def aryl(s,sel):
 mol=assess.compose(s,sel,s.l.q)
 status=str(Chem.SanitizeMol(mol,catchErrors=True))
 if status!='SANITIZE_NONE':return 'chemistry_invalid',[],status
 arom=[e for e in sel if mol.GetBondBetweenAtoms(*s.atoms[e].tolist()).GetIsAromatic()]
 return ('native_aromatic' if arom else 'unclassified'),arom,status

def logits(v):
 return dict(diff=torch.from_numpy(v[0]).clone(),z=torch.from_numpy(np.concatenate(v[1])).clone() if v[1] else torch.empty(0))

G=readj(O/'GEOMETRY_GUARDS.json')
arms=proto['arms']
def spec(a):
 if a=='BEST_RW_X2':a=readj(O/'checks/gate.json')['winner']
 return proto['grids'][a]
def loc(arm,i,sd):
 return O/'samples'/arm/(pkey(i,sd)+'.json')
def same_graph(h):
 return hash_t(h.q,h.f,h.mass,h.ends,h.types,h.target,h.delta,h.g.edge_index,h.g.node_entity,h.g.mask,h.g.edge_entity)
def validate_graph(t,k):
 s=sample(t.i);h=t.h
 assert torch.equal(s.l.q,h.q[:h.m]) and torch.equal(s.f,h.f[:h.m])
 assert torch.equal(rigid(h.q,h.f,t.T,t.R)[:h.m],pose(s,t.T,t.R,k).core_pos)
 assert h.stats['condition_hash']==graph_id(h.sel)
 assert torch.isfinite(h.q).all() and torch.isfinite(h.target).all()
 if not t.reg:return
 mass=torch.bincount(h.f[h.valid],minlength=s.n)
 assert torch.equal(mass,h.mass)
 native=t.T+(t.R@h.delta.unsqueeze(-1)).squeeze(-1)
 world=rigid(h.q,h.f,t.T,t.R)
 mean=torch.zeros(s.n,3).index_add_(0,h.f[h.valid],world[h.valid])/mass[:,None]
 gap=float(norm(mean-native*SCALE).max())
 assert gap<1e-5,gap
 typ=h.g.node_entity[h.offset:h.offset+len(h.f)]
 vi=typ==NID('ligand_virtual')
 assert vi.sum()>=s.n and not (vi&h.valid).any() and all(torch.bincount(h.f[vi],minlength=s.n)>0)
 assert len(h.dummy)==2*len(h.sel)
 for j in h.dummy:
  a=j['id']
  assert typ[a]==NID('ligand_dummy') and h.f[a]==j['owner'] and bool(h.valid[a])==j['active']
  assert torch.equal(h.q[a],s.l.tips[j['direction']])
  assert typ[j['anchor']]==NID('ligand_anchor')
 for (a,b),tp,targ in zip(h.ends.tolist(),h.types.tolist(),(h.target*SCALE).tolist()):
  if tp==EID(names[1]):assert targ==0.
  elif tp==EID(names[2]):
   # Reciprocal target derived in one body's local coordinates, in either direction.
   ok=any((j['mate']==a and h.f[b]==j['owner'] and abs(float(norm(h.q[b]-h.q[j['id']]))-targ)<2e-5) or
          (j['mate']==b and h.f[a]==j['owner'] and abs(float(norm(h.q[a]-h.q[j['id']]))-targ)<2e-5) for j in h.dummy)
   assert ok
  else:
   assert tp==EID(names[0])
   assert any(set(s.atoms[e].tolist())=={a,b} and abs(float(s.target[s.off[e]+v])-targ)<2.e-5 for e,v in h.sel.items())
 t.check.append(dict(k=k,origin_error_A=gap,mass_total=int(mass.sum()),reset_A=0,**h.stats))

def source_build(s,sel):
 try:h=build(s,sel)
 except Chem.rdchem.MolSanitizeException as e:
  category,_,_=aryl(s,sel)
  if category=='unclassified':raise
  return None,category+': '+str(e)
 return h,'ok'
def reject(t,reason,msg):
 t.status=reason;t.error=msg or reason
def rawscore(s,t,sel,ob):
 q=assess.quality(s,t.T,t.R,sel,ob)
 assert q['rigid'] and len(ob.core_pos)==len(s.f)==s.mol.GetNumAtoms()
 ab=int(bool(sel) and not q['short'] and not q['long'])
 phy=int(ab and q['valid'] and q['connected'] and q['collision_ok'] and q['region_ok'])
 idx=torch.tensor([int(s.off[e])+v for e,v in sel.items()],dtype=torch.long)
 d,l,u,v=params(s,idx,ob.core_pos,ob.tips)
 errors=(d-l).abs()
 q.update(physical=phy,all_atoms=1,absolute=ab,edges=len(sel),ok_target=int(bool(sel) and (errors<=.35).all()),
          ok_direction=int(bool(sel) and not q['bad_direction']),ok_nonbond=int(not q['nonbond_clashes']),
          ok_protein=int(not q['pocket_clashes']),ok_overlap=int(not q['hard_overlaps']),
          n_targets_bad=int((errors>.35).sum()),distance_sum_A=float(d.sum()),target_error_sum_A=float(errors.sum()))
 return q
def prior(i,sd,write):
 s=sample(i);p=O/'prior'/(pkey(i,sd)+'.pt')
 assert digest(p)==proto['priors'][p.name]
 v=saved(p);T,R=v['T'],v['R']
 assert v['protocol']==proto['old_protocol'] and v['i']==i and v['seed']==sd and v['keys']==s.keys and torch.equal(v['fragments'],s.f)
 x,_=validate(s,T,R)
 assert torch.equal(x,v['core_A']) and hash_t(T,R,x)==v['signature']
 return T,R

def verify_gpu():
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1
 dev=torch.cuda.get_device_properties(0)
 assert str(dev.uuid).lower().removeprefix('gpu-')==proto['allocation']['uuid'].lower().removeprefix('gpu-')
 assert dev.name==proto['allocation']['name']
 print('verified',os.getpid(),dev.name,dev.uuid,'cuda:0')
 assert int(torch.arange(5,device='cuda:0').square().sum())==30
 torch.cuda.synchronize()
 return torch.cuda.mem_get_info()
