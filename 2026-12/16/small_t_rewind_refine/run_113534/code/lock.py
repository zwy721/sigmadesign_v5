from common_io import *
name=sys.argv[1]
files=[O/k for k in ['start.sh','PROTOCOL.json','GEOMETRY_GUARDS.json','ENVIRONMENT.json','CONFIG_FROZEN.yaml','ASSETS.json','INPUT_MANIFEST.csv']]
files+=[O/'code'/(k+'.py') for k in 'common_io freeze lock archive analysis_io tree_decode tree_dp pathway'.split()]
if name=='SAMPLER_LOCK':
 files.extend([O/'FROZEN.json',O/'checks/archive.json',O/'code/runner.py',O/'code/rewind.py'])
assert not (O/(name+'.json')).exists()
dump(O/(name+'.json'),{str(p.relative_to(O)):digest(p) for p in files})
note('写入并锁定 '+name+'。')
