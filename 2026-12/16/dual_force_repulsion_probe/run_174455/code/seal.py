from common_io import *
assert not (O/'samples/R_ZERO').exists()
fs=['start.sh','CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','PROTOCOL.json','ENVIRONMENT.json','ASSETS.json','INPUT_MANIFEST.csv']
for f in sorted((O/'code').glob('*.py')):
 compile(f.read_text(),str(f),'exec');fs.append('code/'+f.name)
dump(O/'FROZEN.json',{k:digest(O/k) for k in fs})
