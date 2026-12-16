import csv,hashlib,sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
P=Path('experiments/2026-12/13')
seen={}
M=P/'connection_training_route/runs'
lineage=json.load(open(M/'LINEAGE.json'))
pool=json.load(open(M/'manifest.json'))
lookup=dict(zip(pool['ids'],pool['graph_by_id']))
cohort=list(csv.DictReader(open(R/'test_manifest.csv')))
for stage in ('original','template','edge'):
 touched=set()
 for p in lineage['stages'][stage]['logs']:
  for d in map(json.loads,open(p)):
   if d.get('updated',True):touched.update(d.get('inputs',d)['ids'])
 g={lookup[i] for i in touched if i in lookup}
 seen[stage]=dict(route_pool_graphs=len(g),fresh_parent_hits=sum(int(r['parent']) in g for r in cohort),fresh_exact_complex_hits=sum(int(r['complex']) in touched for r in cohort))
 assert all(int(r[stage])==int(int(r['parent']) in g) for r in cohort)
checks={}
for f in P.glob('joint_batch_eval/runs/*/evaluation_inputs.json'):
 d=json.load(open(f));key={(v['split'],v['id'],v['graph']) for v in d}
 assert key=={(s,v['id'],v['graph']) for s,k in [('calibration_check','holdout'),('diagnostic','diagnostic')] for v in pool[k]}
 checks[str(f)]=dict(sha=hashlib.sha256(f.read_bytes()).hexdigest(),ids=len(key))
json.dump(dict(exposure=seen,covered=checks),open(R/'checks/exposure_replication.json','w'),indent=2)
