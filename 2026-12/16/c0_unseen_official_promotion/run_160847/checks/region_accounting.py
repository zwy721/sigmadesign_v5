"""Decompose the preregistered regional balance. No rescoring or change to promotion."""
from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader(open(root/'PER_TRAJECTORY_RESULTS.csv')))
index={(r['id'],r['seed'],r['arm']):r for r in rows}
audit=[]
for scope in ['OFFICIAL_C0_UNSEEN_STRICT','OFFICIAL_C0_UNSEEN_PARENT','OFFICIAL_ALL_MULTI','C0_SEEN']:
 for a in ['OLD18_TREE','OLD18_TREE_OPEN']:
  for policy in ['_UNCOND','_TRIG']:
   rr=[r for r in rows if r[scope]=='1' and r['arm']==a+policy]
   def val(r):return int(r['raw_region_ok'])
   base=lambda r:index[r['id'],r['seed'],'OLD18_ORIG']
   valid=[r for r in rr if r['complete']=='1']
   missing=[r for r in rr if r['complete']=='0']
   assert all(r['status']=='source_disconnected' for r in missing)
   gain=sum(val(r)>val(base(r)) for r in valid)
   loss=sum(val(r)<val(base(r)) for r in valid)
   skipped=sum(val(base(r)) for r in missing)
   assert gain-loss-skipped==sum(val(r)-val(base(r)) for r in rr)
   audit.append(dict(scope=scope,arm=a+policy,n=len(rr),skipped=len(missing),orig_region_pass_among_skipped=skipped,observed_pairs=len(valid),observed_gain=gain,observed_loss=loss,locked_net=gain-loss-skipped))
with open(root/'checks/region_accounting.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(audit[0]));w.writeheader();w.writerows(audit)
