"""Run-only independent pilot validation, no training or connection head calls."""
import analyze as a
from contacts import *
guardfiles()
gate=readj(O/'checks/selected.json')
c.archive=PREV;setup('cpu',False);activate('R_ZERO')
pilot=[];witness=Counter()
for i in proto['first32']:
 for sd in proto['seeds']:
  d={r:state(r,i,sd) for r in list(ARCH)+arms}
  T,R=prior(i,sd,False)
  for arm,r in d.items():
   base=NEW if arm==NRW else None if arm in [NEW,REF] or arm.endswith('MAIN') else arm[0]+'_W2_MAIN' if arm.endswith('_RW') else NEW if arm[0]=='P' else REF
   if not base:assert r['init']==hash_t(T,R)
   elif r['complete']:assert r['init']==d[base]['terminal']
  for main,pre in [('P_W2_MAIN',NEW),('R_W2_MAIN',REF)]:
   if d[main]['complete']:
    k=next(j for j,x in enumerate(spec(main)['time']) if x<=.35)
    first=readj(loc(main,i,sd))['steps']
    archived=readj(ARCH[pre]/'samples'/pre/(pkey(i,sd)+'.json'))['steps']
    witness[main+'_before_force_same']+=int(first[k]['pre']==archived[k]['pre'])
  for r in d.values():r['elapsed']=r['pack_share_s']
  pilot.append(prepare(d,gate['winner']))
ps=[];effects=[];clash=[]
for x,y in comparisons:contrast(pilot,'first32',x,y,ps,effects,clash)
records,details,heads,swap=solve({(d['R_BASE']['id'],d['R_BASE']['seed']):{k:z['selected'] for k,z in d.items()} for d in pilot})
for r in effects:
 sub=[x for x in records if (x['left'],x['right'],x['metric'])==(r['left'],r['right'],r['metric'])]
 if sub:assert sum(z['net'] for z in sub)==r['added']-r['removed']
res=dict(ok=True,protocol=version,outputs=a.verified,new_trajectories=len(recaps),steps=sum(z['updates'] for z in recaps),sampled_scores=len(heads),events_checked=len(records),prefix=witness)
print(res)
dump(O/'checks/pilot_audit.json',res)
