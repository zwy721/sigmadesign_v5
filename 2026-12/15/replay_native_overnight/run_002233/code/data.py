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
start=1797265353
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
 f=O/'STATUS.json';s=readj(f)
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
 progress('freeze',steps={'A':0,'B':0})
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
 pool=defaultdict(list)
 for g in sorted(ids):pool[int(fold(g),16)%10].append(g)
 sets={'train':sum([pool[k] for k in range(7)],[]),'dev':pool[7],'test':pool[8]+pool[9]}
 # One complex per parent, chosen without consulting pose, N, label support or any model result.
 groups=[];db=sqlite3.connect('file:'+str(TR/'official.sqlite')+'?mode=ro&immutable=1',uri=True)
 for key,n in [('train',1000),('dev',128),('test',256)]:
  pop=sorted(sets[key],key=lambda g:side(('order-15441',g)))[:n];assert len(pop)==n
  for j,g in enumerate(pop):
   i=min(ids[g],key=lambda i:side(('example-67513',i)))
   row,=db.execute('select record from examples where ok=1 and id=?',(i,)).fetchone()
   groups.append(dict(split=key,order=j,id=100000+i,complex=i,parent=g,scaffold=fold(g),source_sha=side(row)))
 assert len({x['parent'] for x in groups})==len(groups)
 assert len({x['scaffold'] for x in groups})==len({(x['scaffold'],x['split']) for x in groups})
 reg=[1,2,12,13,17,43,73,75,76,81]
 old=[x for x in listed(D/'INPUT_MANIFEST.csv') if int(x['id']) in reg]
 assert len(old)==len(reg)
 export(O/'INPUT_MANIFEST.csv',old)
 export(O/'SPLITS.csv',groups)
 original=readj(D/'CONFIG_FROZEN.yaml')
 cfg={k:original[k] for k in ('sampler','final','metrics_v1','init_mode','refresh_steps','provisional','precision','targets','sampling')}
 cfg['arms']=['PRED_FIXED','PRED_DYNAMIC']
 cfg['bench']=dict(workers=4,batch=4,max_nodes=3600,max_edges=30000)
 dump(O/'CONFIG_FROZEN.yaml',cfg)
 shutil.copyfile(D/'ASSETS.json',O/'ASSETS.json')
 m=readj(TR/'manifest.json')
 files=[TR/'manifest.json',SRC,H/'shared_connector_joint/scripts/cohort.py',O/'code/data.py',O/'run.sh',*sorted((D/'scripts').glob('*.py')),*sorted(Path('sigmadesign5').rglob('*.py')),*sorted((Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock/diff').glob('*.py'))]
 git=subprocess.run(['git','rev-parse','HEAD'],text=True,capture_output=True)
 ver={'local_head':git.stdout.strip() or None,'git_error':git.stderr,'published_reference':'82cbfb508079607b3e8b33bc7c75d18f092c09382a4c7f5e04817b6af001f0b2','sources':{str(p):digest(p) for p in files},'versions':{k:metadata.version(k) for k in ['torch','torch-geometric','numpy','scipy','rdkit','e3nn']},'python':sys.version}
 t=torch.linspace(1.,.001,18)**3;ns=torch.linspace(.1**.5,0,18)**2
 proto=dict(start=start,deadline=deadline,training_deadline=deadline-3600,wall_budget_s=28800,reserve_s=3600,
    correction_limit=2,dev_expansions=1,step_cap_per_arm_including_redos=30000,short=3000,save_every=1000,long=[10000,20000,30000],
    assets=assets,base_D='trained edge-30k lineage, joint phase step_000000, fresh optimizers',version=ver,
    label_manifest=m,allocation=readj(O/'checks/device.json'),config=cfg,
    splits='existing route parent universe excluding prior calibration_check and official diagnostics. Murcko no chirality, empty one family. SHA256 first 24 hex mod 10. 0..6 train,7 dev,8..9 test, ordered by fixed hashes; one complex per parent. IDs +100000 preserve train namespace.',
    split_sha=digest(O/'SPLITS.csv'),samples=groups,regression_ids=reg,regression_seeds=[28109,46703],train_seeds=[15511,37003],eval_seeds=[14317,28109,46703],
    time=t.tolist(),dt=(t[:-1]-t[1:]).tolist(),noise=ns.tolist(),scale=2.7,
    training=dict(trainable=['bond_head','bond_embedding','candidate_proj','template_head'],native='frozen EMA',shared='frozen',optimizer='new AdamW per branch',lr=1e-4,wd=1e-4,clip=1.,batch=4,loss='objective.connection_loss 1 CE + 1 rms-soft-ce-v1. Existing masks and ordered domain. No unsupported negatives.',stream='epoch shuffled parent cycles, balanced available stages and seed/frame rotations. two parents per step, two observations per parent at identical t: A noise1,noise2; B noise1,replay. 25% variant replaces only one noise2 alternately. No differentiable rollout.',shuffle=821043),
    calibration=dict(phases=[[0,3],[4,10],[11,16]],metrics=['centroid_step_A','atom_step_A','max_radius_A','atom_radius_A'],warning_floors=[[9,13,17,24],[4,7,16,23],[2,4,15,22]],severe_floors=[[16,23,26,36],[9,14,24,34],[5,8,22,32]],screen_caps=[[22,32,36,45],[14,23,34,43],[9,14,32,42]],formula='warn=max(floor,1.35*p99,4*noise_sd), severe=max(floor,2*p99,1.15*max,6*noise_sd); reject calibration if above screen caps. severe radius hard safety, separate from late escape. persistent=three consecutive outward increases of same COM above warning radius, total increase >4A. rotation/det/orthogonality 1e-3. No clamping.'),
    selection=dict(primary='multi only. All plans including failures. Preserve singles separately. free decoder_D k17.',bootstrap='paired parent resampling x10000, seed 81271',dev=[64,128],gate='B-A joint >=3pp and B>=C0 and at least 3 distinct winning parents and >=2 nonnegative seeds; B fixed-state replay micro F1>=A and true-positive count>=A and retained C0 hits >= A minus 1% truth, output nonempty. Each of absolute bond, collision and region >=A-3pp. build errors increase <=3pp vs A and no new recurrent failure >=3 parents with same new cause. complete and no hard faults.',expansion='once if delta in [-3,3) or conflicting directions or concentrated improvement',corrections='stability -> both LR /2. reference F1 forgetting >=1pp or weakening after high replay -> 25%. coverage gap -> balanced stage/error enrichment. representation -> train shared projection and attention at 0.1x head LR. one variable per decision. hard error blocks promotion.',
      best='among eligible paired milestones rank by joint B then B-A then physical combined, earliest tie. nonpromotion keep short diagnosis only, by geometric eligibility then B-A then B. stop after two consecutive non-improving points with worse physical geometry.',test='ordered prefix by observed throughput and remaining wall budget, seal once. C0/A/B DYNAMIC and matched B FIXED, no further tuning.'))
 lock(O/'PROTOCOL.json',proto)
 lock(O/'FROZEN.json',{n:digest(O/n) for n in ['ASSETS.json','CONFIG_FROZEN.yaml','SPLITS.csv','INPUT_MANIFEST.csv','PROTOCOL.json']})
 logdecision('从已过滤的 8200 个父分子中按无手性 Murcko 骨架分组，预先固定训练 1000、开发 128、测试 256。仅保证本轮头训练隔离。旧面板只校准运动检查。')
 print('frozen',len(groups),digest(O/'PROTOCOL.json'))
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
