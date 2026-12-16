"""How much of each added field survives the joint rotational and translational limits?"""
from common_io import *
import numpy as np
from collections import defaultdict
guardfiles()
rows=listed(O/'checks/forces.csv')
pool=defaultdict(list)
for r in rows:
 a=r['arm']
 i=int(r['id']);seed=int(r['seed'])
 log=readj(O/'samples'/a/f'{i}_{seed}.json')
 for z in log['steps']:
  if z['alpha']==0:continue
  for scope in ['first32' if r['panel']=='first32' else 'next96','all_available','N'+strata(int(r['N']))]:
   pool[scope,a].append(z)
out=[]
for (scope,a),steps in sorted(pool.items()):
 active=[z for z in steps if z['pairs_active']]
 assert len(set(z['alpha'] for z in steps))==1
 row=dict(arm=a,scope=scope,alpha=steps[0]['alpha'],windows=len(steps),active=len(active),limited=sum(z['factor']<1 for z in active),
   limited_pct=100*sum(z['factor']<1 for z in active)/max(1,len(active)),near_zero_pairs=sum(z['near_zero'] for z in active))
 for quantity,values in [('factor',[z['factor'] for z in active]),('effective_slope',[z['alpha']*z['factor'] for z in active]),
    ('rms_ratio',[z['rep_rms']/z['native_rms'] for z in active if z['native_rms']>0]),('dT_bound_A',[z['dT_bound_A'] for z in active]),
    ('dR_bound_rad',[z['dR_bound_rad'] for z in active])]:
  for p in [10,50,95]:
   row[quantity+'_p'+str(p)]=np.percentile(values,p) if values else None
 out.append(row)
export(O/'checks/saturation.csv',out)
changes=[]
for side in ['R','P']:
 observed=[r for r in listed(O/'checks/onset.csv') if r['arm']==side+'_W2_MAIN']
 for panel in ['all','first32','next96']:
  ids=readj(O/'PROTOCOL.json')
  use=[r for r in observed if panel=='all' or int(r['id']) in ids[panel]]
  changes.append(dict(arm=side+'_W2_MAIN',panel=panel,n=len(use),same_pre=sum(int(r['same_pose_before_onset']) for r in use),
                changed_endpoint=sum(not int(r['same_final_endpoints']) for r in use)))
export(O/'checks/early_changes.csv',changes)
print(changes)

# Record every warning with native baseline evidence wherever a matching step exists.
G=readj(O/'GEOMETRY_GUARDS.json')
warn=[]
for r in rows:
 if not int(r['warnings']):continue
 a=r['arm'];name=r['id']+'_'+r['seed']+'.json'
 orig={'P_W2_MAIN':(DEV,NEW),'R_W2_MAIN':(H,REF)}.get(a)
 if not orig:orig=(DEV,NRW) if a.startswith('P_') else (O,'R_ZERO')
 reference=readj(orig[0]/'samples'/orig[1]/name)['steps']
 for z in readj(O/'samples'/a/name)['steps']:
  if not z['warnings']:continue
  partner=next((h for h in reference if h['k']==z['k']),None)
  for key in z['warnings']:
   gate=G['stages'][z['guard_phase']]
   warn.append(dict(id=r['id'],seed=r['seed'],arm=a,k=z['k'],t=z['t'],metric=key,value=z[key],warning=gate['warning'][key],severe=gate['severe'][key],extra_active=int(bool(z['pairs_active'])),control=orig[1],control_value=partner[key] if partner else None,control_warned=int(partner[key]>gate['warning'][key]) if partner else None,same_start=int(partner['pre']==z['pre']) if partner else None))
export(O/'checks/warning_audit.csv',warn)
print('Warning flags',len(warn))
