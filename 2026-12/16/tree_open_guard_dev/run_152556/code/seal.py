from common_io import *
name=sys.argv[1]
files=['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','ASSETS.json','INPUT_MANIFEST.csv','ENVIRONMENT.json','checks/modes.csv','start.sh','execute.sh']
files+=['code/'+s+'.py' for s in 'common_io freeze pathway analysis_io tree_dp tree_decode units records seal'.split()]
assert not (O/'checks/engineering.json').exists()
if name=='SAMPLER_LOCK':
 guardfiles()
 assert readj(O/'checks/cpu.json')['ok']
 files+=['code/openrun.py','code/runner.py','checks/cpu.json','FROZEN.json']
else:assert name=='FROZEN' and not (O/'checks/cpu.json').exists()
dump(O/(name+'.json'),{p:digest(O/p) for p in files})
note('哈希封存 '+name+' '+digest(O/(name+'.json')))
