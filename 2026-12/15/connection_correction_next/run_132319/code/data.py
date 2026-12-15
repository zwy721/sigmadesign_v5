"""Freeze parent and scaffold splits and isolate clean targets from the sampler."""
from pathlib import Path
import json,csv,os,hashlib,random,sys,subprocess,shutil,time,gzip,sqlite3
from collections import Counter,defaultdict
from importlib import metadata
O=Path(os.environ['OUT']);D=Path(os.environ['BASE'])
H=Path('experiments/2026-12/13')
L=H.parent/'12/library_label_fix/runs'
TR=L/'data/train'
SRC=H/'connection_training_route/runs/manifest.json'
PREV=H.parent/'15/replay_native_overnight/run_002233'
start=1797312199
deadline=start+8*3600
def digest(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def readj(p):return json.loads(Path(p).read_text())
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix('.pending'+str(os.getpid()))
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
 tmp.replace(p)
def lock(p,x):
 if Path(p).exists():assert readj(p)==x,p
 else:dump(p,x)
def progress(stage,**kw):
 f=O/'PROGRESS.json';s=readj(f) if f.exists() else dict(start=start,deadline=deadline,status='RUNNING')
 s.update(stage=stage,pid=os.getpid(),updated=time.time(),clock=time.strftime('%F %T %z'),left_s=round(deadline-time.time()),logs='logs/',**kw)
 dump(f,s);print(s['clock'],stage,kw,flush=True)
def listed(p):
 with open(p) as f:return list(csv.DictReader(f))
def export(p,items):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in items for k in x)))
  w.writeheader();w.writerows(items)
def side(p):return hashlib.sha256(str(p).encode()).hexdigest()
def logdecision(txt):
 with open(O/'DECISIONS.md','a') as f:f.write('\n- '+time.strftime('%F %T %z')+'　'+txt+'\n')
def freeze():
 from rdkit import Chem,rdBase
 from rdkit.Chem.Scaffolds import MurckoScaffold as MS
 import torch
 progress('freeze',steps=dict(CTRL=0,FULL=0,RANK=0))
 rdBase.DisableLog('rdApp.warning')
 assets=readj(D/'ASSETS.json')
 for p,h in assets['assets'].items():assert digest(p)==h,p
 route=readj(SRC)
 for k,h in route['identity_sha256'].items():assert digest(L/k)==h
 assert len(route['ids'])==91146
 with gzip.open(L/'plans.jsonl.gz') as f:smiles={v['graph']:v['smiles'] for v in map(json.loads,f)}
 ids=defaultdict(list)
 for i,g in zip(route['ids'],route['graph_by_id'],strict=True):ids[g].append(i)
 assert not set(ids)&{r['graph'] for r in route['holdout']+route['diagnostic']}
 def fold(g):
  m=Chem.MolFromSmiles(smiles[g]);assert m
  scaffold=MS.MurckoScaffoldSmiles(mol=m,includeChirality=False)
  return side(scaffold or '<acyclic>')[:24]
 old=readj(PREV/'PROTOCOL.json')
 assert digest(PREV/'SPLITS.csv')==old['split_sha'] and assets==old['assets']
 for p,h in old['version']['sources'].items():assert digest(p)==h,p
 groups=[v for v in old['samples'] if v['split']!='test']
 exclude={v['scaffold'] for v in old['samples']}
 reserved={v['parent'] for v in old['samples']}
 db=sqlite3.connect('file:'+str(TR/'official.sqlite')+'?mode=ro&immutable=1',uri=True)
 # Use metadata only. No model, input or label materialization for the new test.
 new=0
 for g in sorted(set(ids)-reserved,key=lambda x:side(('next-test-19271',x))):
  a=fold(g)
  if a in exclude or int(a,16)%10<8:continue
  i=min(ids[g],key=lambda i:side(('example-67513',i)))
  record,=db.execute('select record from examples where ok=1 and id=?',(i,)).fetchone()
  groups.append(dict(split='test',order=new,id=100000+i,complex=i,parent=g,scaffold=a,source_sha=side(record)))
  new+=1
  if new==256:break
 assert len({x['parent'] for x in groups})==len(groups)==1128+new
 assert len({x['scaffold'] for x in groups})==len({(x['scaffold'],x['split']) for x in groups})
 for x in groups:assert fold(x['parent'])==x['scaffold']
 manifest=listed(O/'train_manifest.csv')
 assert [(int(r['id']),int(r['parent'])) for r in manifest]==[(r['id'],r['parent']) for r in groups if r['split']!='test']
 for r in manifest:
  for k in ['input','label']:
   rel=Path(k+'s')/(r['id']+'.pt')
   if not (O/rel).exists():shutil.copyfile(PREV/rel,O/rel)
   assert digest(O/rel)==r[k+'_sha']
 export(O/'INPUT_MANIFEST.csv',manifest)
 export(O/'SPLITS.csv',groups)
 git=subprocess.run(['git','rev-parse','HEAD'],text=True,capture_output=True)
 ver=old['version']
 ver.update(local_head=git.stdout.strip() or None,git_error=git.stderr,published_reference='93c230659850246e37a7628b634c161f9e3fff21a3eeb8ecee582f78156a57fb',python=sys.version)
 for pkg,v in ver['versions'].items():assert metadata.version(pkg)==v
 for p in [O/'start.sh',O/'code/rematch.py',O/'code/data.py',PREV/'PROTOCOL.json',PREV/'GEOMETRY_GUARDS.json',PREV/'train_manifest.csv']:
  ver['sources'][str(p)]=digest(p)
 train=old['training']
 train.update(stream='every 1k: 4000 equal-weight slots; same parent order arms. CTRL intermediate noise3000/C0 1000. FULL/RANK same tensors and labels, prior400 / middle noise2400 replay800 / k17 noise300 replay100. Original phase balance within available data. Only valid predecision frames. Reserve prior and noise for missing states. After promotion replace half replay (400+50) with rotating training parents only every 2-3k, no CTRL refresh.',
   rank='add 0.2 * molecule mean softplus(wrong-true), k>0. Single-NoBond. High detached negatives incompatible by true capacity or joint pattern. Discard orbit overlap, unresolved positives. Max 2 per true, 16 per molecule, ties by ID; zero for empty. CE unchanged.',
   arms=['CTRL','FULL','RANK'],state_keys=[0,2,4,6,8,10,12,14,16,17],source='sample_ref, pre-refresh and post-move pre-readout; no k0 noise substitution',refresh='on promotion at 3000 then every 2000 or 3000, hashed training-only rotating windows and immutable schedules')
 gate=dict(primary='multi only; planned denominator incl failures; DYNAMIC a last motion, b fixed-endpoint template rematch, c free decoder_D. physical=atoms & valid & connected & nonempty & absolute [1.1,2.0] & collision & region. success=frozen metrics_v1 raw c. Singles separate.',
  dev='nested 32 x first seed at 1k, 64 x3 at 3k, expand at most once to 128 x3 if unclear/plausible; 128 x3 at 10/20/30k. Offline frozen C0 first 32 x1 and matched noise at every 1k. Micro plus parent macro. Bootstrap 10000 parent clusters seed81271.',
  safety='no unresolved guard, computation or contract errors. construction failure increase <=3pp vs CTRL, no new recurrent category >=3 parents.',
  clear='vs CTRL: physical +3pp and success >=-1.5pp OR success +3pp and physical >=0 with improvement not solely template (a success or actual physical or c-b endpoint gain). >=3 parents with wins and >=2/3 nonnegative seeds in qualifying endpoint.',
  explore='once across run: success and physical >= -2pp vs CTRL and same mechanism positive in each of adjacent 2k,3k (micro F1, true net TP, or common competing-pair accuracy on real k>0). No loss-only gate.',
  expansion='when no clear and any family within 3pp on both axes or mixed directions with improvement. Preserve first 64 results. Never more than one extension.',
  long='10k and 20k: vs C0 physical +3pp success >=0 or success +3pp physical >=+1pp. Both >= matching CTRL. >=3 parents and >=2 nonnegative seeds. Actual physical improvement required.',
  selection='At most one family past 3k. Prefer clear then sum physical+success, physical, then FULL. Best checkpoint among valid common panel milestones by sum then physical then earlier; report C0 too. Test once in frozen order C0, CTRL and best new model after lock.',
  revisions='at most two evidence-based restarts, one variable each within FULL/RANK: rank support, positive preservation, model replay if offline-online discrepancy, LR or rank weight if forgetting. No threshold change. No third family.')
 proto={k:old[k] for k in ['base_D','label_manifest','config','time','dt','noise','scale','train_seeds','eval_seeds','calibration']}
 proto.update(start=start,deadline=deadline,wall_budget_s=28800,reserve='max(3600, 1.3 * projected test and export seconds); based on actual sampling and training times',step_cap_per_continuous_branch=30000,correction_limit=2,dev_expansions=1,short=3000,save_every=1000,long=[10000,20000,30000],version=ver,assets=assets,allocation=readj(O/'checks/device.json'),samples=groups,
  splits='identical train/dev order from run_002233. New test hash order next-test-19271, Murcko buckets 8/9 excluding every earlier parent and scaffold, one complex per parent. No historical test reuse.',split_sha=digest(O/'SPLITS.csv'),training=train,selection=gate,
  geometry_guards_sha=digest(O/'GEOMETRY_GUARDS.json'),compatibility='motion only. Test actual build, on sanitized cross-aromatic native fragmentation exception block weakest implicated edge (tie higher index), rerun same select on residual support, <=4 total. No conversion. Chemistry-invalid = failure, unclassified implementation error = stop. If not validated within 45min retain original single candidate. All models recollect.',
  regression=[[100938,15511],[104008,15511],[100921,15511],[104008,37003],[138221,15511],[100938,37003]]+[[int(next(r['id'] for r in manifest if r['split']=='train' and int(r['N'])==n)),37003] for n in [min(int(r['N']) for r in manifest if r['split']=='train'),max(int(r['N']) for r in manifest if r['split']=='train')]])
 lock(O/'PROTOCOL.json',proto)
 lock(O/'FROZEN.json',{n:digest(O/n) for n in ['ASSETS.json','CONFIG_FROZEN.yaml','SPLITS.csv','INPUT_MANIFEST.csv','PROTOCOL.json','train_manifest.csv','GEOMETRY_GUARDS.json']})
 logdecision(f'锁定 1000 训练、128 开发、新留出 {new}。旧留出仅按标识和骨架排除。沿用原分期守卫，三臂重新采样。未查看本轮成绩前锁定晋级与修正上限。')
 progress('frozen',holdout=new,protocol=digest(O/'PROTOCOL.json'))

def prepare(section='train'):
 import torch
 from sigmadesign5.connection_data import Dataset
 from sigmadesign5.connection_input import Layouts,supervision
 torch.set_num_threads(1)
 if section=='test':
  selected=readj(O/'TEST_LOCK.json')['ids']
 else:selected=[x['id'] for x in readj(O/'PROTOCOL.json')['samples'] if x['split'] in ('train','dev')]
 ds=Dataset(TR)
 lay=Layouts(ds.bodies);records=[]
 for row in readj(O/'PROTOCOL.json')['samples']:
  idx=row['id']
  if idx not in selected:continue
  j=row['complex']; raw=ds.db.execute('select record from examples where id=?',(j,)).fetchone()[0]
  assert side(raw)==row['source_sha']
  r=ds[j];assert r['source']['graph_id']==row['parent']
  inp=r['inputs'];keys=[v['body'] for v in inp['fragments']]
  pocket,frame=ds.pocket(inp)
  assert torch.isfinite(pocket.xyz).all() and pocket.xyz.abs().max()<100
  item=dict(keys=keys,graph=pocket.graph,element=pocket.element)
  l=lay.get(tuple(keys));y,z=supervision(l,r['targets'])
  assert (y>0).sum()==len(r['targets']['bonds'])
  assert not len(y) or (l.allowed[:,:2].all() and not l.allowed[:,2:].any())
  fp=O/'inputs'/f'{idx}.pt';lp=O/'labels'/f'{idx}.pt'
  for path,obj in [(fp,item),(lp,dict(fragments=inp['fragments'],targets=r['targets'],origin=frame.origin,axes=frame.axes))]:
   if not path.exists():
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);tmp.replace(path)
  records.append(dict(id=idx,complex=j,parent=row['parent'],split=row['split'],N=len(keys),low_rank=int(any(b['rank']<2 for b in l.bodies)),mono=int(any(len(b['q'])==1 for b in l.bodies)),nodes=len(pocket.xyz)+len(l.q),pairs=len(y),options=sum(map(len,l.options)),input_sha=digest(fp),label_sha=digest(lp),unreachable=len(r['targets']['unreachable']),valid_template=len(z),truth=len(r['targets']['unreachable'])+len(r['targets']['bonds'])))
  if len(records)%200==0:print('prepared',len(records))
 export(O/(section+'_manifest.csv'),records)
 print('preparation',len(records),Counter(v['N'] for v in records))
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:prepare()
