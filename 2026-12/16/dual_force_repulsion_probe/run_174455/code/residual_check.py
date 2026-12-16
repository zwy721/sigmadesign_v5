"""What still fails once the original inter-fragment clash clears?"""
from common_io import *
from collections import defaultdict
guardfiles()
by=defaultdict(dict)
for r in listed(O/'PER_TRAJECTORY_RESULTS.csv'):
 by[r['report']][(r['id'],r['seed'])]=r
pairs=[('R_W2','R_BASE'),('R_W1','R_BASE'),('R_W2','R_ZERO'),('R_W1','R_ZERO'),('R_W2','R_W1'),('P_W2_MAIN','P_BASE')]
for policy in ['_UNCOND','_TRIG']:
 for method in ['P_W1','P_W2']:pairs.append((method+policy,'P_ZERO'+policy))
 pairs.append(('P_W2'+policy,'P_W1'+policy))
checks='connected valid region_ok absolute ok_protein ok_overlap ok_target ok_direction'.split()
drift=[];blocked=[]
for a,b in pairs:
 for key,x in by[a].items():
  y=by[b][key]
  if not int(x['complete']) or not int(y['complete']):continue
  z=dict(id=x['id'],seed=x['seed'],parent=x['parent'],N=x['N'],left=a,right=b,stratum=x['stratum'],panel=x['panel'])
  flags={k:int(x[k]) for k in checks}
  if int(x['ok_nonbond']) and not int(y['ok_nonbond']):
   blocked.append(dict(**z,was_min_A=y['min_nonbond_A'],now_min_A=x['min_nonbond_A'],before_pocket=y['pocket_clashes'],
                       after_pocket=x['pocket_clashes'],success=int(x['success']),physical=int(x['physical']),
                       newly_blocked_by_pocket=int(not flags['ok_protein'] and int(y['ok_protein'])),
                       **{'fail_'+k:1-v for k,v in flags.items()}))
  drift.append(dict(**z,delta_radius=float(x['max_radius_A'])-float(y['max_radius_A']),region_gained=int(x['region_ok'])>int(y['region_ok']),
      region_lost=int(x['region_ok'])<int(y['region_ok']),lost_success=int(x['success'])<int(y['success']),
      gained_success=int(x['success'])>int(y['success']),new_pocket=int(x['ok_protein'])<int(y['ok_protein']),
      new_bad_length=int(x['bad_length'])>0 and int(y['bad_length'])==0,new_bad_direction=int(x['bad_direction'])>0 and int(y['bad_direction'])==0))
export(O/'checks/cleared_with_residuals.csv',blocked)
import numpy as np
out=[];rads=[]
for a,b in pairs:
 for sc in ['all','2-3','4-6','7+','first32','next96']:
  def group(raw):return [r for r in raw if r['left']==a and r['right']==b and sc in ('all',r['stratum'],r['panel'])]
  v=group(blocked)
  out.append(dict(left=a,right=b,scope=sc,cleared=len(v),**{k:sum(z[k] for z in v) for k in ['success','physical','newly_blocked_by_pocket']+['fail_'+m for m in checks]}))
  d=group(drift)
  q=np.percentile([r['delta_radius'] for r in d],[5,50,95])
  rads.append(dict(left=a,right=b,scope=sc,n=len(d),p05_A=q[0],median_A=q[1],p95_A=q[2],**{k:sum(z[k] for z in d) for k in ['region_gained','region_lost','gained_success','lost_success']},
              **{'lost_and_'+k:sum(z[k] and z['lost_success'] for z in d) for k in ['new_pocket','new_bad_length','new_bad_direction']}))
export(O/'checks/remaining_failures.csv',out)
export(O/'checks/radial_drift.csv',rads)
print(len(blocked),len(drift))
