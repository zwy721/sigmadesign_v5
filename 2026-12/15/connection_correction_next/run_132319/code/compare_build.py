"""Training-only same-weights C0 audit. Separate recovered cases, changed co-batches and unaffected packs."""
from data import *
import numpy as np
def run():
 before=listed(PREV/'samples/train_C0/results.csv')
 after=listed(O/'samples/train_C0/results.csv')
 assert len(before)==len(after)==2000
 groups=defaultdict(Counter);deltas=[]
 for j,(b,a) in enumerate(zip(before,after,strict=True)):
  assert (a['id'],a['seed'],a['init'])==(b['id'],b['seed'],b['init'])
  batch=before[j//4*4:j//4*4+4]
  stopped=[v for v in batch if v['status']!='ok']
  key='old_failure' if b['status']!='ok' else 'shared_batch' if stopped else 'unaffected'
  g=groups[key]
  g['planned']+=1
  g['failed_now']+=int(a['status']!='ok')
  for item in ('physical','success'):
   g[item+'_old']+=int(b[item]);g[item+'_new']+=int(a[item])
  for item in ('output','terminal','first','physical','success'):
   g[item+'_different']+=int(a[item]!=b[item])
  if a['terminal']==b['terminal'] and b['status']=='ok':continue
  file=Path('samples/train_C0')/f"{a['id']}_{a['seed']}.json"
  u=readj(PREV/file);v=readj(O/file)
  pairs=list(zip(u['steps'],v['steps']))
  first=next((s['k'] for s,t in pairs if s['post']!=t['post']),None)
  prior_step=min([int(z['steps']) for z in stopped],default=None)
  if first is not None:
   g['before_any_change']+=int(not stopped or first<prior_step)
  deltas.append(dict(id=a['id'],seed=a['seed'],cohort=key,old_stops=[(t['id'],t['seed'],t['steps']) for t in stopped],
     first_motion_hash_change=first,old_failure_step=prior_step,output_changed=a['output']!=b['output'],
     maximum_COM_radius_diff_A=max([abs(s['max_radius_A']-t['max_radius_A']) for s,t in pairs],default=None),
     old_success=b['success'],new_success=a['success'],old_physical=b['physical'],new_physical=a['physical']))
 export(O/'checks/build_change_details.csv',deltas)
 summary=dict(old_protocol=digest(PREV/'PROTOCOL.json'),new_protocol=digest(O/'PROTOCOL.json'),groups={k:dict(v) for k,v in groups.items()})
 dump(O/'checks/build_comparison.json',summary)
 print(summary)
if __name__=='__main__':run()
