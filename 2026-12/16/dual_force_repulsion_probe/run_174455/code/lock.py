from common_io import *
guardfiles()
assert not (O/'SAMPLER_LOCK.json').exists()
dump(O/'SAMPLER_LOCK.json',{k:digest(O/k) for k in ['FROZEN.json','code/runner.py','code/lock.py','execute.sh','checks/cpu.json','checks/calibration.json']})
