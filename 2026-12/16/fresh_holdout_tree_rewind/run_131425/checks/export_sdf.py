"""Post-run lossless SD serialization. Read only graph & XYZ outputs, no network or scoring changes."""
from analysis_io import *
from collections import Counter
guardfiles()
c.archive=O
setup('cpu',False)
p=O/'structures'
out=O/'tmp/sdf_reexport'
out.mkdir(exist_ok=True)
orig=O/'tmp/sdf_aromatic'
orig.mkdir(exist_ok=True)
g={r['name']:r for r in map(json.loads,gzip.open(p/'GRAPHS.jsonl.gz','rt'))}
scores={(v['arm'],int(v['id']),int(v['seed'])):v for v in listed(O/'PER_TRAJECTORY_RESULTS.csv')}
mi={v['name']:v for v in listed(p/'SMILES.csv')}
def topo(m):
 return ([(a.GetAtomicNum(),a.GetFormalCharge(),a.GetTotalNumHs(),a.GetIsAromatic()) for a in m.GetAtoms()],sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()) for b in m.GetBonds()))
expect={};errors=[];fail=[]
with ExitStack() as stack:
 fs={a:stack.enter_context(open(out/(a+'.sdf'),'w')) for a in proto['reports']}
 for name,r in g.items():
  a=r['arm'];i=r['id'];s=sample(i)
  assert tuple(r['keys'])==s.keys
  sc=scores[a,i,r['seed']]
  sel=assess.signature(r['output'])
  m=assess.compose(s,sel,torch.tensor(r['world_A'],dtype=torch.float64))
  Chem.SanitizeMol(m)
  assert Chem.MolToSmiles(m)==mi[name]['smiles']
  expect[name]=topo(m)
  m.SetProp('_Name',name);m.GetConformer().Set3D(True)
  f=fs[a];f.write(Chem.MolToMolBlock(m,kekulize=True))
  for key in ['arm','id','complex','parent','seed','N','status','success','physical','connected','valid','geometry','collision_ok','region_ok','raw_valid','raw_geometry','raw_region_ok','output_hash','output']:
   f.write(f'>  <{key}>\n{sc[key]}\n\n')
  f.write(f">  <SMILES>\n{mi[name]['smiles']}\n\n>  <FRAME>\nprotein world angstrom\n\n$$$$\n")
seen=set()
for a in proto['reports']:
 dst=a+'.sdf'
 if not (orig/dst).exists():shutil.copyfile(p/dst,orig/dst)
 for m in Chem.SDMolSupplier(str(orig/dst),sanitize=False,removeHs=False,strictParsing=True):
  if str(Chem.SanitizeMol(m,catchErrors=True))!='SANITIZE_NONE' or topo(m)!=expect[m.GetProp('_Name')]:fail.append(m.GetProp('_Name'))
 for m in Chem.SDMolSupplier(str(out/dst),sanitize=True,removeHs=False,strictParsing=True):
  assert m is not None
  n=m.GetProp('_Name')
  assert n not in seen and topo(m)==expect[n],n
  seen.add(n)
  errors.append(float(np.linalg.norm(m.GetConformer().GetPositions()-g[n]['world_A'],axis=1).max()))
assert max(errors)<1e-4 and seen==set(g)
for a in proto['reports']:
 dst=a+'.sdf';(out/dst).replace(p/dst)
info=dict(readback=len(seen),initial_aromatic_roundtrip_issues=len(fail),initial_issue_records=fail,method='RDKit MolToMolBlock kekulize=True on identical input, sanitized readback',atom_order_charge_hcount_aromatic_bond_mismatch=0,max_error_A=max(errors))
print(len(seen),len(fail),max(errors))
dump(O/'checks/sdf_roundtrip.json',info)
