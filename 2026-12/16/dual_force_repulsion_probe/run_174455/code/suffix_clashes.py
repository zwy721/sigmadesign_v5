"""Supplement to the control-matched comparisons. Bin by contact distance before the suffix."""
from common_io import *
from collections import defaultdict
guardfiles()
by=defaultdict(dict)
for r in listed(O/'PER_TRAJECTORY_RESULTS.csv'):
 by[r['report']][(r['id'],r['seed'])]=r
out=[]
for a in by:
 if a.endswith(('_BASE','_MAIN')):continue
 src=a[0]+('_W2_MAIN' if 'W2' in a else '_BASE')
 for scope in ['all','2-3','4-6','7+','first32','next96']:
  for lo,hi in [(0.,.8),(.8,1.6)]:
   rr=[by[a][key] for key,x in by[src].items() if int(x['connected']) and int(x['complete']) and x['min_nonbond_A'] and lo<=float(x['min_nonbond_A'])<hi and scope in ('all',x['stratum'],x['panel'])]
   assert all(int(x['refined']) for x in rr)
   out.append(dict(scope=scope,source=src,arm=a,low_A=lo,high_A=hi,clashed=len(rr),resolved=sum(int(x['ok_nonbond']) for x in rr),physical=sum(int(x['physical']) for x in rr),success=sum(int(x['success']) for x in rr)))
export(O/'checks/entered_suffix.csv',out)
