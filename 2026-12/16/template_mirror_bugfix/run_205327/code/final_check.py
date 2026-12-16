from common_io import *
from collections import Counter,defaultdict
import pandas as pd,numpy as np
C=O/'checks'
guardfiles()
for p,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/p)==h
for s in (C/'main.sha256').read_text().splitlines():
 h,p=s.split('  ',1);assert digest(p)==h
proto=readj(O/'PROTOCOL.json');assert digest(O/'PROTOCOL.json')==readj(C/'unit_tests.json')['protocol']==readj(C/'full_complete.json')['protocol']
X=Path(os.environ['ARCHIVE'])
for p,h in proto['archive'].items():assert digest(p)==h
for name in ['DELIVERABLES.sha256','SAMPLES.sha256']:
 for ln in (X/name).read_text().splitlines():
  h,f=ln.split('  ',1)
  assert digest(X/f)==h,f
a=pd.read_csv(C/'library_audit.csv');z=pd.read_csv(C/'rejected_orders.csv')
c=a.merge(z[['row_id','order_id','drop']].drop_duplicates(),how='left')
c['removed']=c['drop'].notna()
new=(c.min_13_dist_mapped<1.60)&(c.min_13_dist_donor>=1.60)
print('under1.6',new.sum(),c[new].body.nunique(),len(c[new&~c.removed]))
print('angle',c[c.small_ring==1].shape,c[c.small_ring==1].min_13_angle_donor.min(),c[c.small_ring==1].min_13_dist_donor.min())
print('high',c[c.min_rmsd>.3].row_id.nunique(),c.min_rmsd.max())
print('retained sub80',c[(~c.removed)&(c.min_13_angle_mapped<80)].groupby('body').size())
print('negative',c[c.orientation=='reflection'].shape,c[c.removed].groupby('orientation').size())
c.groupby(['orientation','removed']).agg(ports=('port','count'),bodies=('body','nunique')).to_csv(C/'orientation.csv')
v=c.drop_duplicates(['row_id','order_id']);v=v.assign(focus=v.skeleton.isin('CFFF OOOP CCCC CCCO CCCCOOO'.split()))
for key in ['core_RMSD','delta_rmsd']:
 b=pd.cut(v[key],[-.001,.03,.06,.09,.12,.15,.18,.21,.25,.30,.35,.40,.45,.5,.55,.6,.7,1.,2.,np.inf])
 v.groupby(['focus','orientation',b],observed=False).agg(orders=('order_id','size'),removed=('removed','sum')).to_csv(C/(key+'_distribution.csv'))
raw=listed(O/'PER_TRAJECTORY_RESULTS.csv')
assert len(raw)==8064
blocks=defaultdict(dict)
for r in raw:
 key=int(r['id']),int(r['seed'])
 assert r['report'] not in blocks[key];blocks[key][r['report']]=r
assert set(blocks)=={(i,s) for i in proto['first32']+proto['next96'] for s in proto['seeds']}
assert all(len(v)==21 for v in blocks.values())
waves=list(map(json.loads,open(O/'logs/performance.jsonl')))
assert len(waves)==20 and sum(z['n'] for z in waves)==3840
w=sum(z['steps'] for z in waves);new_count=0;ok=0;eq=0;steps=0
for panel in ('first32','next96'):
 for d in readj(C/(panel+'_replayed.json')):
  for k,r in d.items():
   new_count+=1;ok+=r['complete'];steps+=r['verified_steps'];eq+=r['verified_heads']
assert w==steps and new_count==3840 and eq==8184
assert ok==sum(z['n']-z['no_output'] for z in waves)
assert len(list((O/'samples').glob('*/*.pt')))==ok
assert len(list((O/'samples').glob('*/*.json')))==new_count
assert len(listed(O/'PAIRED.csv'))==2604
success={r['arm']:int(r['success']) for r in listed(O/'SUMMARY.csv') if r['scope']=='all'}
out=[]
for r in listed(C/'hop2_taxonomy.csv'):
 z=blocks[int(r['id']),int(r['seed'])];key='M2_W1_TRIG' if r['arm']=='P_W1_TRIG' else 'R_M2_W2'
 cur=z[key];old=z[r['arm']]
 out.append(dict(**r,new=key,new_complete=cur['complete'],new_nonbond=cur['ok_nonbond'],new_hop2=cur['hop2'],new_success=cur['success'],old_success=old['success']))
export(C/'historical_followup.csv',out)
print(pd.DataFrame(out).groupby(['arm','last_class']).agg(n=('id','size'),observed=('new_complete',lambda x:sum(map(int,x))),cleared=('new_nonbond',lambda x:sum(map(int,x)))))
print('steps',steps,eq,ok)
dump(C/'verification.json',dict(protocol=digest(O/'PROTOCOL.json'),main_sha_unchanged=True,baseline_rechecked=True,steps=steps,attempts=new_count,outputs=ok,matched_head_checks=eq,observations=len(raw),unique_pairs=len(blocks),static_remaining_under_1_60=int((new&~c.removed).sum()),success=success))
