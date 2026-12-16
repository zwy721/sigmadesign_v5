"""Independent membership reconstruction based on run_131425/checks/independent_history.py."""
from pathlib import Path
import csv,json,gzip,hashlib
from collections import defaultdict
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles
o=Path(__file__).resolve().parents[1]
root=Path('experiments/2026-12')
m=root/'13/connection_training_route/runs'
src=root/'12/library_label_fix/runs'
def load(p):return json.loads(p.read_text())
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def sk(s):
 mol=Chem.MolFromSmiles(s)
 Chem.RemoveStereochemistry(mol)
 return MurckoScaffoldSmiles(mol=mol,includeChirality=False) or '<acyclic>'
def digest(b):return hashlib.sha256(b).hexdigest()
route=load(m/'manifest.json')
lookup=dict(zip(route['ids'],route['graph_by_id'],strict=True))
full={int(r['id']):int(r['parent']) for r in rows(src/'label_before_after.csv') if r['split']=='train'}
assert len(full)==100000 and all(full[k]==v for k,v in lookup.items())
with gzip.open(src/'plans.jsonl.gz') as f:parents={r['graph']:r['smiles'] for r in map(json.loads,f)}
used={}
pool=set()
for stage in ['original','template','edge']:
 touched=set()
 for p,h in load(m/'LINEAGE.json')['stages'][stage]['logs'].items():
  assert digest(Path(p).read_bytes())==h
  with open(p) as f:
   for d in map(json.loads,f):
    if d.get('updated',True):touched.update(d.get('inputs',d)['ids'])
 used[stage]={full[i] for i in touched}
 pool.update(lookup[i] for i in touched if i in lookup)
black=set.union(*used.values())
core={g:sk(parents[g]) for g in black}
smi={parents[g] for g in black}
scaf=set(core.values())
assert len(black)==8358 and len(pool)==8200 and len(scaf)==4644
with (o/'checks/C0_blacklist.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['parent','canonical','achiral_murcko','route_pool',*used])
 for g in sorted(black):w.writerow([g,parents[g],core[g],int(g in pool),*[int(g in used[k]) for k in used]])
audit=rows(o/'test_manifest.csv')
strict=[]
for r in audit:
 s=r['canonical'];c=sk(s)
 assert digest(c.encode())[:24]==r['scaffold']
 assert int(r['connector_seen'])==int(s in smi)
 assert int(r['scaffold_hit'])==int(c in scaf)
 if r['OFFICIAL_C0_UNSEEN_STRICT']=='1':
  assert s not in smi and c not in scaf
  strict.append(int(r['id']))
assert strict==load(o/'TEST_LOCK.json')['scopes']['OFFICIAL_C0_UNSEEN_STRICT']['ids']
print(json.dumps(dict(all_rows=len(audit),official_strict=strict,parent_matches=0,scaffold_matches=0,training_parents=len(black),route_only=len(pool),unhashed_scaffold_comparison=True,blacklist_sha=digest((o/'checks/C0_blacklist.csv').read_bytes()))))
