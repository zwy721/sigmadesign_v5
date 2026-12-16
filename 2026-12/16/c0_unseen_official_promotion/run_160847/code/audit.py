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
from sigmadesign.joint.runtime import paths
ds=Dataset(L/'data/test')
official=torch.load(paths()['split'],weights_only=True)
assert digest(paths()['split'])==ds.manifest['split_sha256']
print(paths()['library'],ds[1]['source'],official['test'][1],len(official['train']))
history=listed(M/'PARENT_HISTORY.csv')
diag={int(v['id']):v for v in history if v['split']=='diagnostic'}
for i,(p,l,*_) in enumerate(official['test']):
 r=ds[i]
 assert (r.get('inputs',r)['pocket'],r.get('source',r)['ligand'])==(p,l)
 mol=Chem.MolFromMolFile(str(ds.root/l))
 assert mol and Chem.MolToSmiles(mol)==diag[i]['canonical']
print(Counter((int('inputs' in ds[i]),len(ds[i].get('inputs',{}).get('fragments',[]))) for i in diag))
hist=history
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
exposed=set.union(*visits.values()); assert set(pool)<=exposed
black={fold(sm[g]) for g in exposed}
print('blacklist',len(exposed),len(black))
dump(O/'tmp/black.json',dict(smiles=sorted(sm[g] for g in exposed),scaffolds=sorted(black)))
files=[M/'LINEAGE.json',M/'PARENT_HISTORY.csv',M/'manifest.json',D/'INPUT_MANIFEST.csv',L/'plans.jsonl.gz',L/'label_before_after.csv',L/'data/test/manifest.json',paths()['split']]
lay=Layouts(ds.bodies)
allrows=[];selected=[]
for i,(p,l,*_) in enumerate(official['test']):
 r=ds[i];d=diag[i];s=d['canonical'];g=rev.get(s)
 assert ('' if g is None else str(g))==d['parent']
 inp=r.get('inputs')
 n=len(inp['fragments']) if inp else r.get('fragments',0)
 sh=fold(s);hit=g in exposed;mult=bool(inp and n>1)
 item=dict(id=i,complex=i,parent=g if g is not None else 100000+sorted(set(v['canonical'] for v in diag.values())).index(s),graph=d['parent'],canonical=s,scaffold=sh,split='test' if mult else 'singles' if inp else 'unsupported',N=n,stratum=strata(n) if n>1 else 'single',supported=int(bool(inp)),reason=r.get('reason',''),ligand=l,pocket=p,seeds='14317,28109,46703',**tags(g),scaffold_hit=int(sh in black),C0_SEEN=int(mult and hit),OFFICIAL_ALL_MULTI=int(mult),OFFICIAL_C0_UNSEEN_PARENT=int(mult and not hit),OFFICIAL_C0_UNSEEN_STRICT=int(mult and not hit and sh not in black))
 allrows.append(item)
 if not inp:continue
 keys=[v['body'] for v in inp['fragments']]
 pk,frame=ds.pocket(inp)
 assert torch.isfinite(pk.xyz).all()
 layout=lay.get(tuple(keys))
 fp=O/'inputs'/f'{i}.pt';ff=O/'frames'/fp.name
 torch.save(dict(keys=keys,graph=pk.graph,element=pk.element),fp)
 torch.save(dict(origin=frame.origin,axes=frame.axes),ff)
 item.update(low_rank=int(any(b['rank']<2 for b in layout.bodies)),mono=int(any(len(b['q'])==1 for b in layout.bodies)),nodes=len(pk.xyz)+len(layout.q),pairs=len(layout.pairs),options=sum(map(len,layout.options)),input_sha=digest(fp),frame_sha=digest(ff))
 selected.append(item)
assert len(allrows)==100 and len(selected)==77
eng=[r for r in listed(W/'INPUT_MANIFEST.csv') if r['split']=='train']
assert {int(r['id']) for r in eng}=={k for k,s in readj(W/'PROTOCOL.json')['engineering']}
for r in eng:
 f=Path('inputs')/(r['id']+'.pt');assert digest(B/f)==r['input_sha'];shutil.copyfile(B/f,O/f)
export(O/'test_manifest.csv',allrows)
export(O/'INPUT_MANIFEST.csv',selected+[{k:v for k,v in r.items() if k in selected[0]} for r in eng])
scope={}
for k in ('OFFICIAL_C0_UNSEEN_STRICT','OFFICIAL_C0_UNSEEN_PARENT','OFFICIAL_ALL_MULTI','C0_SEEN'):
 subset=[r for r in allrows if r[k]]
 scope[k]=dict(n=len(subset),parents=len({r['parent'] for r in subset}),ids=[r['id'] for r in subset],parent_hit=sum(r['connector_seen'] for r in subset),scaffold_hit=sum(r['scaffold_hit'] for r in subset))
print(scope)
assert scope['OFFICIAL_C0_UNSEEN_STRICT']['parent_hit']==scope['OFFICIAL_C0_UNSEEN_STRICT']['scaffold_hit']==0
past={}
for folder in [D,H,W,H.parents[1]/'tree_open_guard_dev/run_152556',H.parents[1]/'fresh_holdout_tree_rewind/run_131425']:
 path=folder/'INPUT_MANIFEST.csv';files.append(path);rs=listed(path)
 past[folder.name]=dict(rows=len(rs),official_ids=[int(v['id']) for v in rs if int(v['id']) in diag and (folder==D or v.get('pocket')==official['test'][int(v['id'])][0])],parents_also_in_panel=len(set(r['parent'] for r in selected)&{int(v['parent']) for v in rs if v['parent'].isdigit()}))
stats=dict(stages={k:dict(pool=len(v&set(pool)),full=len(v),logs=readj(M/'LINEAGE.json')['stages'][k]) for k,v in visits.items()},pool=len(pool),full=len(exposed),black_scaffolds=len(black),history_checked=len(hist),scopes=scope,previous=past,singles=[r['id'] for r in selected if r['N']==1],unsupported=Counter(r['reason'] for r in allrows if not r['supported']),sources={str(p):digest(p) for p in files})
dump(O/'checks/split_integrity.json',stats)
dump(O/'tmp/internal.json',dict(**stats,official=allrows))

