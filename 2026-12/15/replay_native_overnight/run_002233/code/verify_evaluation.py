"""Audit completed paired results, without running a model or touching test choices."""
from data import *
import math,statistics
def offline_checks():
 manifest=listed(O/'train_manifest.csv')
 ids={int(v['id']):int(v['parent']) for v in manifest if v['split']=='dev'}
 out=[]
 shared={}
 for path in sorted((O/'offline').glob('*/frames_128.csv')):
  grouped=defaultdict(list);pair=defaultdict(dict)
  for v in listed(path):
   i,sd,k=[int(v[a]) for a in ('id','seed','k')]
   assert ids[i]==int(v['parent']) and k in range(2,17,2)
   a=v['branch'];domain=v['domain']
   key=(i,sd,k,domain)
   assert a not in pair[key]
   pair[key][a]=v
   assert shared.setdefault(key,(v['sig'],v['positive']))==(v['sig'],v['positive'])
   grouped[(domain,a,k)].append(v)
  for g in pair.values():
   assert set(g)=={'A','B','C0'}
   for v in g.values():
    assert int(v['tp'])==int(g['C0']['tp'])+int(v['recover_vs_C0'])-int(v['delete_vs_C0'])
    assert int(v['fp'])==int(g['C0']['fp'])-int(v['remove_vs_C0'])+int(v['extra_fp_vs_C0'])
    assert int(v['truth'])==int(v['tp'])+int(v['fn'])
    assert int(v['pred'])==int(v['tp'])+int(v['fp'])
  for (domain,a,k),g in sorted(grouped.items()):
   sums={col:sum(int(v[col]) for v in g) for col in ['tp','fp','truth','pred','recover_vs_C0','delete_vs_C0','retain_vs_C0','remove_vs_C0','extra_fp_vs_C0','exact','nonempty','compatible','corrected','removed','lost','new_fp']}
   losses=[float(v['template_loss']) for v in g if v['template_loss']]
   out.append(dict(pair=path.parent.name,domain=domain,arm=a,k=k,t=g[0]['t'],states=len(g),parents=len(set(x['parent'] for x in g)),f1=2*sums['tp']/max(1,sums['truth']+sums['pred']),template_ce=statistics.mean(losses) if losses else None,**sums))
 if out:export(O/'checks/offline_by_step.csv',out)
 return out
def audit():
 p=readj(O/'PROTOCOL.json');test=readj(O/'TEST_RESULTS.json')
 lock=readj(O/'TEST_LOCK.json');best=readj(O/'best.json')
 assert lock['protocol']==digest(O/'PROTOCOL.json')
 assert lock['recipe']==best['recipe'] and lock['step']==best['step'] and lock['checkpoints']==best['files']
 for v in best['files'].values():assert digest(v['path'])==v['sha']
 assert lock['ids']==[v['id'] for v in p['samples'] if v['split']=='test'][:lock['n']]
 for k,v in readj(O/'FROZEN.json').items():assert digest(O/k)==v
 for f,h in readj(O/'TRAIN_LOCK.json')['code'].items():assert digest(O/'code'/f)==h
 assert digest(O/'start.sh')==readj(O/'TRAIN_LOCK.json')['entry']
 assert digest(O/'code/roll.py')==readj(O/'checks/regression_pass.json')['source']
 assert digest(O/'code/engine.py')==readj(O/'SAMPLER.json')['engine']
 assert digest(O/'GEOMETRY_GUARDS.json')==readj(O/'checks/regression_pass.json')['guards']
 assert all(digest(f)==v for f,v in p['version']['sources'].items())
 parent={};scaffold={};ids=set()
 for s in p['samples']:
  assert s['parent'] not in parent and s['id'] not in ids
  parent[s['parent']]=s['split'];ids.add(s['id'])
  assert scaffold.setdefault(s['scaffold'],s['split'])==s['split']
 off=offline_checks()
 expected={(i,sd) for i in lock['ids'] for sd in p['eval_seeds']}
 groups={};nsteps=0;warning=0;first={};shared_noise=0;paired_initial=0;fixed_check=0
 for tag in ('C0','A','B','B_FIXED'):
  root=O/'samples'/('test_'+tag)
  spec=readj(root/'version.json')
  if tag!='C0':assert spec['sha']==best['files'][tag[0]]['sha']
  assert spec['arm']==('FIXED' if tag=='B_FIXED' else 'DYNAMIC')
  data={}
  for f in root.glob('[0-9]*_*.json'):
   v=readj(f);x=v['row'];k=(x['id'],x['seed'])
   assert k not in data and k in expected
   assert parent[x['parent']]=='test'
   assert x['steps']==len(v['steps']) and x['init']==first.setdefault(k,x['init'])
   paired_initial+=1
   for j,t in enumerate(v['steps']):
    assert t['k']==j and t['t']==p['time'][j] and t['dt']==p['dt'][j] and t['noise']==p['noise'][j]
    assert t['reset_A']==0 and t['ortho_det_max']<1.e-3
    assert t['pre']==(x['init'] if j==0 else v['steps'][j-1]['post'])
    assert t['reverse']==first.setdefault((k,j),t['reverse'])
    shared_noise+=1;nsteps+=1;warning+=int(bool(t['warnings']))
   assert int(x['success'])==int(all(x.get(key,0) for key in ('valid','all_atoms','connected','geometry','collision_ok','region_ok')) and (x['N']==1 or x['pred']>0))
   if x['status']=='ok':
    assert x['steps']==17 and x['terminal']==v['steps'][-1]['post']
    assert x['success']==x['reference_success']+x['novel_success']
   else:assert x['status']=='condition_error' and x['success']==0
   if tag=='B_FIXED':
    b=groups['B'][k]
    assert x['first']==b['first']
    assert [e['post'] for e in v['steps'][:2]]==b['prefix']
    fixed_check+=1
   data[k]=dict(**x,prefix=[e['post'] for e in v['steps'][:2]])
  assert set(data)==expected
  multi=[x for x in data.values() if x['N']>1]
  assert test['arms'][tag]['planned']==len(multi)
  for metric in ('success','physical','absolute','collision_ok','region_ok','geometry','reference_success','novel_success'):
   assert test['arms'][tag][metric]==sum(x.get(metric,0) for x in multi)
  groups[tag]=data
 pairs=[]
 for x,y in (('B','A'),('A','C0'),('B','C0'),('B','B_FIXED')):
  delta=Counter();net=Counter()
  for k in sorted(expected):
   a=groups[x][k];b=groups[y][k]
   if a['N']==1:continue
   z=int(a['success'])-int(b['success'])
   delta[z]+=1;net[a['parent']]+=z
   pairs.append(dict(id=k[0],parent=a['parent'],seed=k[1],N=a['N'],contrast=x+'-'+y,win=z,
    physical_delta=a['physical']-b['physical'],first_same=int(a['first']==b['first']),both_completed=int(a['status']==b['status']=='ok'),
    last_delta=a.get('last_success',0)-b.get('last_success',0),template_net_delta=(a['success']-a.get('last_success',0))*a.get('template_only_flip',0)-(b['success']-b.get('last_success',0))*b.get('template_only_flip',0)))
  z=test['contrasts'][x+'-'+y]['success']
  assert [z['win'],z['loss'],z['tie']]==[delta[1],delta[-1],delta[0]]
  assert math.isclose(100*sum(net.values())/sum(delta.values()),z['pp'],abs_tol=1e-12)
 export(O/'checks/holdout_pairs.csv',pairs)
 proof=dict(ok=True,protocol=digest(O/'PROTOCOL.json'),profiles_verified=True,exclusive_parent=len(parent),exclusive_scaffolds=len(scaffold),
    n_holdout=len(lock['ids']),expected_per_arm=len(expected),verified_start_rows=paired_initial,exogenous_step_checks=shared_noise,steps=nsteps,warning_steps=warning,
    B_first_conditions_and_two_step_pairs=fixed_check,offline_summary_rows=len(off),test_hash=digest(O/'TEST_RESULTS.json'),locked_before_test=True)
 dump(O/'checks/evaluation_integrity.json',proof)
 print(proof)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='dev':print(len(offline_checks()))
 else:audit()
