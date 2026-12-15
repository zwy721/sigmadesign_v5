"""Diagnostic-only precheck: report valence conflicts instead of stopping the whole diagnostic."""
import pathway as p
import runner
from common_io import *
from collections import Counter

original=p.start_again
endpoints=readj(O/'checks/reference_endpoints.json')
def check_then_build(t):
 assert t.arm==p.REF
 s=p.sample(t.i)
 needed=Counter(j for a,b,label in endpoints[str(t.i)] for j in [a,b])
 excess={a:(n,int(s.cap[a])) for a,n in needed.items() if n>s.cap[a]}
 if excess:return p.reject(t,'reference_capacity','frozen atom capacity exceeded (needed, available): '+str(excess))
 return original(t)
p.start_again=check_then_build
if __name__=='__main__':
 try:
  code=runner.invariant()
  assert (O/'checks/primary_complete.json').exists()
  info=dict(protocol=p.version,sha={f:digest(O/f) for f in ['checks/reference_endpoints.json','reference.sh','code/reference_checked.py']})
  lock=O/'checks/reference_lock.json'
  if lock.exists():assert readj(lock)==info
  else:dump(lock,info)
  runner.sweep(code,reference=True)
 except BaseException:
  progress('HALTED',failure=p.traceback.format_exc())
  raise
