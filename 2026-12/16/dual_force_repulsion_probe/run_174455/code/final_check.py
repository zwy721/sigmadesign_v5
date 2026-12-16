"""Final archive integrity and independent aggregation checks; CPU only."""
from common_io import *
from collections import Counter,defaultdict
guardfiles()
for f,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/f)==h
for f,h in readj(O/'ENVIRONMENT.json')['source_sha256'].items():assert digest(f)==h
for f,h in readj(O/'ASSETS.json')['assets'].items():assert digest(f)==h
p=readj(O/'PROTOCOL.json')
for f,h in p['archive'].items():assert digest(f)==h
ids=p['first32']+p['next96'];seeds=p['seeds']
assert len(ids)==len(set(ids))==128 and len(seeds)==3
planned={(i,s) for i in ids for s in seeds}
for i,sd in planned:
 f=f'{i}_{sd}.pt'
 assert digest(O/'prior'/f)==p['priors'][f]
tab=defaultdict(dict)
for r in listed(O/'PER_TRAJECTORY_RESULTS.csv'):
 a=r['report'];key=int(r['id']),int(r['seed'])
 assert key not in tab[a]
 tab[a][key]=r
assert len(tab)==13
for t in tab.values():assert set(t)==planned and set(Counter(x['parent'] for x in t.values()).values())=={3}
def eligible(x,scope):return scope in ['all',x['stratum'],x['panel']]
summary=listed(O/'SUMMARY.csv')
metrics='connected valid all_atoms absolute physical success ok_nonbond ok_protein ok_overlap ok_direction ok_target region_ok collision_ok'.split()
for r in summary:
 rr=[x for x in tab[r['arm']].values() if eligible(x,r['scope'])]
 assert len(rr)==int(r['n'])>0
 for k in metrics:
  assert int(r[k])==sum(int(x[k]) for x in rr)
for s in listed(O/'PAIRED.csv'):
 k=s['metric']
 if k not in metrics:continue
 x=tab[s['left']];y=tab[s['right']]
 diff=Counter(int(x[q][k])-int(y[q][k]) for q in x if eligible(x[q],s['scope']))
 assert int(s['n'])==sum(diff.values()) and int(s['increased'])==diff[1] and int(s['decreased'])==diff[-1]
 assert abs(float(s['delta_mean'])-100*(diff[1]-diff[-1])/int(s['n']))<1e-8
for a,t in tab.items():
 if not a.endswith('_TRIG'):continue
 single=tab['P_W2_MAIN' if a=='P_W2_TRIG' else 'P_BASE']
 suffix=tab[a.replace('_TRIG','_UNCOND')]
 for key,r in t.items():
  b=single[key];z=suffix[key]
  if not int(b['connected']):assert not int(r['success']);continue
  run=not int(b['success'])
  pick=run and int(z['complete']) and (int(z['success']) or float(z['min_nonbond_A'])>float(b['min_nonbond_A']))
  assert int(r['refined'])==run and r['selected']==(z if pick else b)['selected']
  assert int(r['success'])==max(int(b['success']),int(z['success']))
def key(x):return tuple(x[k] for k in ['scope','left','right','metric'])
side={key(r):r for r in listed(O/'SIDE_EFFECTS.csv')}
for z in listed(O/'CONTACT_EVENTS.csv'):
 old=side[key(z)]
 assert int(z['n'])==int(old['both_outputs'])
 assert int(z['added'])-int(z['removed'])==int(z['net'])==float(old['added'])-float(old['removed'])
 assert float(old['right_events'])==int(z['right_count']) and float(old['left_events'])==int(z['left_count'])
safety=readj(O/'checks/verification.json')
obs=listed(O/'checks/forces.csv')
assert safety['new_attempts']==len(obs)==96*11+288*7
assert sum(int(x['updates']) for x in obs)==safety['new_updates']
for r in listed(O/'MECHANISM.csv'):
 assert int(r['pose_net'])+int(r['options_net'])==int(r['after'])-int(r['before'])
file_counts={f:len(listed(O/f)) for f in ('SUMMARY.csv','PER_TRAJECTORY_RESULTS.csv','PAIRED.csv','CONTACT_EVENTS.csv','MECHANISM.csv','CLASH_TRANSITIONS.csv','SIDE_EFFECTS.csv','PERFORMANCE.csv','checks/saturation.csv')}
assert len(list((O/'samples').rglob('*.json')))==len(obs)
assert len(list((O/'prior').glob('*.pt')))==384
res=dict(ok=True,plans=len(planned),parents=len(ids),seed_list=seeds,analysis_views=len(tab),data_rows=file_counts,protocol=digest(O/'PROTOCOL.json'),guard_files=True)
print(res)
dump(O/'checks/aggregation.json',res)
