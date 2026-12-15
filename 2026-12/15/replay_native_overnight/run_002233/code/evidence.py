"""In-place verification of the frozen acquisition protocol. No optimizer steps."""
from metrics import *

@torch.no_grad()
def before_training():
 dest=O/'checks'/ 'replay_join.json'
 if dest.exists():
  assert readj(dest)['source']==digest(__file__)
  return
 jobs=jobs_for(ids_for('train'),proto['train_seeds'],listed(O/'train_manifest.csv'))
 # Reopen original complete co-batch from disk. No new trajectory generation.
 group=next(jobs[j:j+4] for j in range(0,len(jobs),4) if all(record(i,sd)['nfe']==17 for i,sd in jobs[j:j+4]))
 result=[]
 for k in (2,16):
  frames=[next(v for v in record(i,sd)['frames'] if v['k']==k) for i,sd in group]
  inputs=[(i,sd,f,0) for (i,sd),f in zip(group,frames)]
  points=reads(inputs)
  matched=connector_features([p[0] for p in points],[rng(i,sd,k,'connection_frame') for i,sd in group],k)
  for (ob,h,sig),(_,v),(i,sd) in zip(points,matched,group):
   s=sample(i)
   pred=select(s,heads(s,ob,h))[0]
   old=record(i,sd)['decisions'][k]['graph']
   delta=float((h-v).abs().max())
   assert pred==old and torch.allclose(h,v,atol=1.e-5,rtol=1.e-5),(i,sd,k,delta)
   result.append(dict(id=i,seed=sd,k=k,sig=sig,identical=bool(torch.equal(h,v)),max_error=delta,first_prediction_reproduced=True))
  # Independent call to forward_marginal and place, plus isolated-view hook
  # must agree with the scalar-only path used to compute A's cached features.
  obs=reads([(i,sd,f,1) for (i,sd),f in zip(group,frames)])
  streams=[seed_noise(i,sd,k,1)+3209 for i,sd in group]
  check=connector_features([v[0] for v in obs],streams,k)
  for (o,h,sig),(_,g),(i,sd),info in zip(obs,check,group,result[-len(group):]):
   assert torch.allclose(h,g,atol=1.e-5,rtol=1.e-5)
   info['noise_hook_delta']=float((h-g).abs().max())
   info['noise_sig']=sig
   info['num_candidates']=len(o.layout.pairs)
   assert torch.equal(o.time,ts[k])
 lock(dest,dict(version=version,source=digest(__file__),samples=result))
 logdecision('训练前在原共批的 k=2 和 16 重建实原子视图。缓存特征与回放编码、头预测与原选图、加噪特征与标量钩子分别一致。详见 checks/replay_join.json。')

def trace_chemistry():
 index('train')
 if (O/'test_manifest.csv').exists():index('test')
 setup(net=False)
 dest=O/'checks/chemistry_failures.csv';events=[]
 for folder in sorted((O/'samples').glob('*')):
  if not folder.is_dir():continue
  for path in sorted(folder.glob('*_*.json')):
   row=readj(path)
   if row.get('status')!='condition_error':continue
   s=sample(row['id'])
   sel=assess.signature(list(row['decisions'].values())[-1]['graph'])
   m=assess.compose(s,sel,s.l.q)
   v=Chem.SanitizeMol(m,catchErrors=True)
   b=[m.GetBondBetweenAtoms(*s.atoms[e].tolist()) for e in sel]
   events.append(dict(group=folder.name,id=row['id'],seed=row['seed'],k=len(row['steps']),sanitize=str(v),n=len(sel),aromatic=sum(x.GetIsAromatic() for x in b),rings=sum(x.IsInRing() for x in b),error=row['row']['error']))
 if events:export(dest,events)
 print('Condition errors',len(events),'aromatic cross-bonds',sum(x['aromatic']>0 for x in events))
 return events

def reproduce():
 # Only called on an actual motion incident. Do not remove the stop latch.
 p=readj(O/'STOP.json')
 src=Path(p['path']);file=src/'failure.pt'
 z=saved(file);jobs=z['jobs']
 tag=jobs[0]['model'];test=any(x['i'] in ids_for('test') for x in jobs)
 setup_gpu(test=test)
 if tag!='C0':
  r,a,k=tag.split('_')
  path=O/'models'/r/(a+'_'+k+'.pt')
  c.dec.load_state_dict(saved(path)['decoder'])
 arm=jobs[0]['mode']
 check=dict(model=tag,arm=arm,source=digest(file),location=p['path'],expected=p['reason'].splitlines()[-1],states=[])
 for e in jobs:
  s=sample(e['i']);X,orth=validate(s,e['T'],e['R'])
  assert e['version']==version and s.keys==tuple(e['keys'])
  assert e['k']==p['step']
  rec=dict(id=e['i'],seed=e['seed'],orth=orth,T_A=(e['T']*SCALE).tolist(),pre=hash_t(e['T'],e['R']),last=e['trace'][-1] if e['trace'] else None)
  if e.get('next_pose') is not None:
   U,V=e['next_pose']
   rec.update(next_finite=bool(torch.isfinite(U).all() and torch.isfinite(V).all()))
   if rec['next_finite']:
    rec.update(jump_A=norm(U-e['T']).mul(SCALE).tolist(),post=hash_t(U,V))
  check['states'].append(rec)
 selected=[(x['i'],x['seed']) for x in jobs]
 try:
  simulate(selected,arm,tag,readj(O/'GEOMETRY_GUARDS.json'),True,reg=True,verify=True)
 except Exception as exc:check['replayed']=traceback.format_exc().splitlines()[-1]
 else:check['replayed']='NOT_REPRODUCED'
 check['same']=check['replayed']==check['expected']
 dump(src/'reproduction.json',check)
 print(check['expected'],check['replayed'],check['same'])
if __name__=='__main__':
 if sys.argv[1]=='diagnose':reproduce()
 else:trace_chemistry()
