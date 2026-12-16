from archive import *
from collections import defaultdict
rows_all=listed(O/'PER_TRAJECTORY_RESULTS.csv')
panels=defaultdict(dict)
for t in rows_all:
 for k in ['id','parent','seed','N']:t[k]=int(t[k])
 panels[t['arm']][grp(t)]=t
winner=readj(O/'checks/gate.json')['winner']
def save(t,name):export(O/'checks'/(name+'.csv'),t)
pairs=[];drift=[];refs=[];shifts={}
if winner:
 c.archive=PREV;setup("cpu",False)
 for key,t in panels['BEST_RW_X2'].items():
  if not val(t,'complete'):continue
  id_,sd=t['id'],t['seed'];b=spec(winner)['base']
  _,src=load_base(b,id_,sd)
  u=saved(loc('BEST_RW_X2',id_,sd).with_suffix('.pt'))
  shifts[key]=float((norm(u['T']-src['T'])*SCALE).sum())
 rad=listed(O/'checks/radial_drift.csv')
 for t in rad:
  if t['arm']!='BEST_RW_X2':continue
  scope=t['scope']
  eligible=[v for k,v in shifts.items() if scope=='all' or scope=='seed'+str(k[1]) or scope=='N'+panels['BEST_RW_X2'][k]['stratum']]
  t['com_sum_A_median'],t['com_sum_A_p95']=np.quantile(eligible,[.5,.95]).tolist()
 save(rad,'radial_drift')
for a,table in panels.items():
 if a.endswith('_BASE'):continue
 b=spec(a)['base'];q=panels[b]
 for scope in ['all','N7+']:
  keys=[k for k,t in table.items() if scope=='all' or t['N']>=7]
  l=[table[k] for k in keys]
  r=[q[k] for k in keys]
  # Deployment simulation versus raw archive in addition to matched comparison.
  for policy in ['quality','nonbond']:
   use=[u if val(u,policy+'_use_refined') or not val(v,'connected') else v for u,v in zip(l,r)]
   for rec in pair(use,r,scope,a+' - '+b,metrics):pairs.append(dict(policy=policy+'_vs_archive',**rec))
  for k in ['ok_nonbond','physical','success']:
   for z in ['quality','nonbond']:
    n=[(u,v) for u,v in zip(l,r) if val(u,z+'_trigger')]
    if k=='success':
     refs.append(dict(scope=scope,arm=a,policy=z,n=len(l),triggered=len(n),actual_steps=sum(val(u,'steps') for u,v in n),
        selected=sum(val(u,z+'_use_refined') for u,v in n),reference_passes=sum(val(v,k) for v in r),
        added=sum(val(u,'success') for u,v in n),
        with_pre_rewind_template=sum(val(u,'same_template_success') for u,v in n)))
save(pairs,'policy_vs_archive')
save(refs,'policy_budget')
print('X2 COM displacement sum versus first-pass source', np.quantile(list(shifts.values()),[.5,.95]) if winner else None)
