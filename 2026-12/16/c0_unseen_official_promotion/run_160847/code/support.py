from common_io import *
from collections import Counter
import gzip,multiprocessing as mp
from types import SimpleNamespace
from sigmadesign.joint.runtime import paths
from sigmadesign.joint.release_graphs import read_observation,publication_scripts
from sigmadesign5.templates import isolated_core,body_key
from rdkit import Chem,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold as MS
import torch
rdBase.DisableLog('rdApp.*')
assert not (O/'TEST_LOCK.json').exists()
L=Path('experiments/2026-12/12/library_label_fix/runs')
lib=SimpleNamespace(release=paths()['library'],templates_by_condition={(r['core_id'],r['condition_id']) for r in map(json.loads,gzip.open(L/'published.jsonl.gz'))})
publication_scripts()
bodies=set(torch.load(L/'bodies.pt',weights_only=True))
bl=readj(O/'tmp/black.json');seen=set(bl['smiles']);sc=set(bl['scaffolds'])
def probe(x):
 name,p=x
 try:
  mol=Chem.MolFromMolFile(str(p))
  if mol is None:return 'unreadable',None
  can=Chem.MolToSmiles(mol)
  if can in seen:return 'parent_hit',None
  if side(MS.MurckoScaffoldSmiles(mol=mol,includeChirality=False) or '<acyclic>')[:24] in sc:return 'scaffold_hit',None
  src=read_observation(lib,p)
  if len(src.rep.units)<2:return 'single',None
  if not all(body_key(u.core_id,isolated_core(src.molecule,list(u.rigid_atom_set))) in bodies for u in src.rep.units):return 'unavailable_body',None
  return 'supported',(name,can,len(src.rep.units),p.with_name(p.stem+'_pocket10.pdb').exists())
 except Exception as e:return type(e).__name__,str(e)[:250]
raw=Path('/data2/zhouwanyao/geom_crossdocked_20261022/raw')
scan=readj(O/'tmp/scan.json')
data={'CrossDocked_extra':[(n,Path(root)/n) for n,root in scan['names'].items()]}
for key in ('posebusters_8278563','pdbbind_v2020_ligands','pdbbind_v2020_ligands_historical_compatible'):
 data[key]=[(str(p.relative_to(raw)),p) for p in sorted((raw/key).rglob('*.sdf')) if 'start_conf' not in p.name]
out=dict(roots=scan['roots'],definition='Other named pocket10 ligand files outside official train and test, plus external ligand SDFs. Parent and scaffold both unseen, N>=2 and all isolated bodies available. Columns path, canonical, N, sibling _pocket10.pdb. Ligand support only, no external evaluation.')
with mp.get_context('fork').Pool(6) as pool:
 for key,items in data.items():
  hits=[];errors={};counts=Counter()
  for j,(status,r) in enumerate(pool.imap(probe,items,64)):
   counts[status]+=1
   if status=='supported':hits.append(r)
   elif r:errors.setdefault(status,r)
   if j%10000==0:print(key,j,counts)
  out[key]=dict(counts=counts,examples_errors=errors,entries=hits)
  print(key,counts)
dump(O/'tmp/external.json',out)

