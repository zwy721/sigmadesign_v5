"""Post-hoc stream and checkpoint integrity audit. Does not rank incomplete milestones."""
from data import *
import torch,math,statistics
def audit():
 paths=[p.parent for p in sorted((O/'models').glob('*/latest.json'))]
 plan=readj(O/'pair_stream.json')
 previous={};overall=[]
 for path in paths:
  v=readj(path/'latest.json');spec=readj(path/'spec.json')
  param=readj(path/'parameters.json')
  count=sum(x['elements'] for x in param if x['train'])
  rec=spec['recipe']
  assert spec['protocol']==digest(O/'PROTOCOL.json') and spec['plan']==digest(O/'pair_stream.json')
  steps=v['step']
  increments={}
  for key in 'AB':
   p=v['files'][key]
   assert digest(p['path'])==p['sha']
   ck=torch.load(p['path'],map_location='cpu',weights_only=True)
   assert ck['spec']==spec and ck['cursor']==ck['step']==steps and ck['branch']==key
   assert set(ck['rng'])=={'gpu','py','cpu','numpy'} and ck['rng']['gpu'] is not None
   assert all(torch.isfinite(t).all() for t in ck['decoder'].values())
   names=[x['name'] for x in param if x['train'] and x['name'].split('.')[0] in readp['training']['trainable']]+[x['name'] for x in param if x['train'] and x['name'].split('.')[0] not in readp['training']['trainable']]
   increments[key]={names[j]:int(t['step']) for j,t in ck['optimizer']['state'].items()}
   assert set(names)==set(increments[key])
   if key=='A':first=ck['decoder']
  equal=[k for k in first if torch.equal(first[k],ck['decoder'][k])]
  assert all(not (not x['train'] and x['name'] not in equal) for x in param)
  changed=sum(x['name'] not in equal for x in param)
  assert changed
  records={}
  for line in (path/'curve.jsonl').read_text().splitlines():
   try:x=json.loads(line)
   except Exception:continue
   if x['step']<=steps:records[x['step']]=x
  assert sorted(records)==list(range(1,steps+1))
  assert increments['A']==increments['B']
  # The original objective skips template backward when all legal domains are singletons.
  skipped=[j for j,a in records.items() if a['A']['template']==0 and a['B']['template']==0]
  for name,n in increments['A'].items():
   group=name.split('.')[0]
   assert n==steps-len(skipped) if group in ('candidate_proj','template_head','bond_embedding') else n==steps,(name,steps,n)
  seen=Counter();time_bins=Counter();same=0
  for j,vv in enumerate(plan[:steps],1):
   u=records[j]
   assert [v[:3] for v in u['stream']]==vv
   assert all(math.isfinite(u[a][k]) for a in 'AB' for k in ('bond','template','total','grad'))
   assert [v[5] for v in u['stream']].count(True)==round(4*rec['ratio'])
   for k,(i,s,z,t,signature,take) in enumerate(u['stream']):
    assert t==readp['time'][z]
    seen[i]+=1;time_bins[z]+=1
    for l in (2*k,2*k+1):
     assert u['B']['sigs'][l]==(signature if take and l%2 else u['A']['sigs'][l])
     if (j,l) in previous:assert previous[(j,l)]==u['A']['sigs'][l]
     previous[(j,l)]=u['A']['sigs'][l]
     same+=u['B']['sigs'][l]==u['A']['sigs'][l]
  assert same==4*steps*(1-rec['ratio'])
  stats=dict(model=path.name,pair_steps=steps,template_skip=skipped,trainable=count,A_B_variables_different=changed,shared_observations=same,all_per_arm=4*steps,
       unique_train_parent=len(seen),min_visits=min(seen.values()),max_visits=max(seen.values()),times=time_bins)
  for a in 'AB':
   g=[u[a]['grad'] for u in records.values()]
   stats[a]=dict(preclip_median=statistics.median(g),preclip_max=max(g),over_one=sum(z>1 for z in g))
  overall.append(stats)
  print(stats)
 dump(O/'checks/training_integrity.json',overall)
if __name__=='__main__':
 readp=readj(O/'PROTOCOL.json')
 audit()
