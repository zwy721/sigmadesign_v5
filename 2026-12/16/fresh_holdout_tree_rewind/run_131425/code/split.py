from common_io import *
import gzip,shutil
from collections import Counter,defaultdict
from rdkit import Chem,rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold as MS
from functools import lru_cache
import torch
from sigmadesign5.connection_data import Dataset
from sigmadesign5.connection_input import Layouts
assert not (O/'TEST_LOCK.json').exists()
A=Path('experiments/2026-12/15/replay_native_overnight/run_002233')
B=A.parents[1]/'connection_correction_next/run_132319'
W=H.parents[1]/'small_t_rewind_refine/run_113534'
P=A.parents[2]/'13'
L=P.parent/'12/library_label_fix/runs'
M=P/'connection_training_route/runs'
rdBase.DisableLog('rdApp.warning')
progress('split')
route=readj(M/'manifest.json')
for k,h in route['identity_sha256'].items():assert digest(L/k)==h
with gzip.open(L/'plans.jsonl.gz') as f:sm={v['graph']:v['smiles'] for v in map(json.loads,f)}
rev={s:g for g,s in sm.items()};assert len(sm)==len(rev)==8765
pool=defaultdict(list)
for i,g in zip(route['ids'],route['graph_by_id'],strict=True):pool[g].append(i)
assert len(pool)==8200
@lru_cache(None)
def fold(s):
 m=Chem.MolFromSmiles(s);assert m
 sc=MS.MurckoScaffoldSmiles(mol=m,includeChirality=False)
 Chem.RemoveStereochemistry(m)
 assert sc==MS.MurckoScaffoldSmiles(mol=m,includeChirality=False)
 return side(sc or '<acyclic>')[:24]
pan=defaultdict(list)
def add(src,s,g):
 assert rev.get(s)==g
 pan[src].append((g,s,fold(s)))
files=[M/'LINEAGE.json',M/'PARENT_HISTORY.csv',D/'INPUT_MANIFEST.csv',L/'plans.jsonl.gz',L/'label_before_after.csv',M.parent/'scripts/history.py']
for root in [A,B]:
 f=root/'SPLITS.csv';files.append(f)
 assert readj(root/'PROTOCOL.json')['split_sha']==digest(f)
 for r in listed(f):
  if root==B and r['split']!='test':continue
  g=int(r['parent']);assert fold(sm[g])==r['scaffold']
  add(root.name+'_'+r['split'],sm[g],g)
assert [len(v) for v in pan.values()]==[1000,128,256,256]
for f in sorted(P.glob('**/manifest.json')):
 files.append(f);m=readj(f)
 for k in ('holdout','diagnostic'):
  assert m[k]==route[k]
  for v in m[k]:add(str(f.relative_to(P))+'_'+k,v['canonical'],v['graph'])
cal=Path('runs/edge_score_calibration_20261213_112211/SPLIT.json')
files.append(cal);assert digest(cal)==route['split_sha256']
for v in readj(cal)['samples']:add(v['split'],v['canonical'],v['graph'])
hist=listed(M/'PARENT_HISTORY.csv')
diag={int(r['id']):r['canonical'] for r in hist if r['split']=='diagnostic'}
for v in listed(D/'INPUT_MANIFEST.csv'):
 s=diag[int(v['id'])];assert side(s)[:20]==v['parent']
 add('native_'+v['split'],s,rev.get(s))
assert len(pan['native_DEV'])==10 and len(pan['native_MAIN'])==64
old={g for a in pan.values() for g,s,h in a if g!=None};scaf={h for a in pan.values() for g,s,h in a}
eligible=[g for g in set(pool)-old if fold(sm[g]) not in scaf]
counts=Counter(int(fold(sm[g]),16)%10 for g in eligible)
print('eligible',len(eligible),counts)
candidates=sorted(eligible,key=lambda g:(max(0,8-int(fold(sm[g]),16)%10),side(('fresh-tree-rewind-161256',g))))
ds=Dataset(L/'data/train')
lay=Layouts(ds.bodies)
selected=[];singles=0
for g in candidates:
 j=min(pool[g],key=lambda i:side(('example-67513',i)))
 r=ds[j];assert r['source']['graph_id']==g
 inp=r['inputs'];keys=[v['body'] for v in inp['fragments']]
 if len(keys)==1:singles+=1;continue
 assert len(keys)>1
 idx=j+100000
 pk,frame=ds.pocket(inp)
 assert torch.isfinite(pk.xyz).all()
 l=lay.get(tuple(keys))
 fp=O/'inputs'/f'{idx}.pt';ff=O/'frames'/fp.name
 torch.save(dict(keys=keys,graph=pk.graph,element=pk.element),fp)
 torch.save(dict(origin=frame.origin,axes=frame.axes),ff)
 record,=ds.db.execute('select record from examples where id=?',(j,)).fetchone()
 selected.append(dict(id=idx,complex=j,parent=g,split='test',N=len(keys),low_rank=int(any(b['rank']<2 for b in l.bodies)),mono=int(any(len(b['q'])==1 for b in l.bodies)),nodes=len(pk.xyz)+len(l.q),pairs=len(l.pairs),options=sum(map(len,l.options)),input_sha=digest(fp),frame_sha=digest(ff),source_sha=side(record),order=len(selected),scaffold=fold(sm[g]),stratum=strata(len(keys)),seeds='14317,28109,46703'))
 if len(selected)==256:break
assert len(selected)==256
new={v['parent'] for v in selected};folds={v['scaffold'] for v in selected}
assert len(new)==256 and not new&old and not folds&scaf
print('selected',Counter(v['stratum'] for v in selected),len(folds))
lookup={int(r['id']):int(r['parent']) for r in listed(L/'label_before_after.csv') if r['split']=='train'}
visits={}
for stage in ['original','template','edge']:
 m=readj(M/'LINEAGE.json')['stages'][stage]
 ids=[]
 for p,h in m['logs'].items():
  assert digest(p)==h
  for r in map(json.loads,open(p)):
   if r.get('updated',True):ids.extend(r.get('inputs',r)['ids'])
 assert len(ids)==m['visits']
 visits[stage]={lookup[i] for i in ids}
 assert len(visits[stage])==m['parents']
def tags(g):
 z={k:int(g in v) for k,v in visits.items()}
 return dict(**z,connector_seen=max(z.values()))
for v in hist:assert all(int(v[k])==b for k,b in tags(rev.get(v['canonical'])).items())
for v in selected:v.update(tags(v['parent']))
eng=[r for r in listed(W/'INPUT_MANIFEST.csv') if r['split']=='train']
assert {int(r['id']) for r in eng}=={k for k,s in readj(W/'PROTOCOL.json')['engineering']}
for r in eng:
 f=Path('inputs')/(r['id']+'.pt');assert digest(B/f)==r['input_sha'];shutil.copyfile(B/f,O/f)
export(O/'test_manifest.csv',selected)
export(O/'INPUT_MANIFEST.csv',selected+[{k:v for k,v in r.items() if k in selected[0]} for r in eng])
stats=dict(pool_parents=len(pool),eligible_bucket_counts=counts,singletons_skipped=singles,parents=len(new),complexes=len(selected),scaffolds=len(folds),historical_matched=len(hist),strata=Counter(v['stratum'] for v in selected),N=Counter(v['N'] for v in selected),C0=Counter(v['connector_seen'] for v in selected),selected_bucket=Counter(int(v['scaffold'],16)%10 for v in selected),sources={str(f):digest(f) for f in files},panels={k:dict(rows=len(a),parent_overlap=len(new&{g for g,s,h in a}),scaffold_overlap=len(folds&{h for g,s,h in a}),canonical_overlap=len({sm[g] for g in new}&{s for g,s,h in a})) for k,a in pan.items()})
dump(O/'checks/split_integrity.json',stats)
print(stats['C0'],stats['selected_bucket'])
note('按父体及非手性 Murcko 骨架双重排除。选中 256 个新父体后才回查三阶段更新日志，与 228 行 PARENT_HISTORY 逐项一致。命中分布 '+str(stats['C0']))
