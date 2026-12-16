from common_io import *
import torch, numpy,rdkit,scipy,copy
assert not (O/'TEST_LOCK.json').exists() and not (O/'OPENED.json').exists()
W=H.parents[1]/'small_t_rewind_refine/run_113534'
F=H.parents[2]/'15/fixed_graph_redenoise/run_214725'
old=readj(W/'PROTOCOL.json')
env=readj(W/'ENVIRONMENT.json')
for p in ['GEOMETRY_GUARDS.json','ASSETS.json','CONFIG_FROZEN.yaml']:
 assert digest(O/p)==readj(W/'FROZEN.json')[p]
for p in ['tree_dp.py','tree_decode.py']:
 assert digest(O/'code'/p)==digest(H/'code'/p)
for f,h in env['source_sha256'].items():assert digest(f)==h,f
for f,h in readj(O/'ASSETS.json')['assets'].items():assert digest(f)==h,f
for k in ['torch','numpy','rdkit','scipy']:assert env[k]==globals()[k].__version__
env.update(local_git=None,base_run=rel(W),archive_commit=None,observed='2026-12-16 13:19 +0800 physical 0, 1/81920 MiB, no processes, UUID checked at launch and in every worker',archive={str(f):digest(f) for f in [W/'PROTOCOL.json',W/'code/rewind.py',H/'code/runpath.py',F/'code/pathway.py']})
dump(O/'ENVIRONMENT.json',env)
m=listed(O/'test_manifest.csv')
assert len(m)==len({r['parent'] for r in m})==256 and all(int(r['N'])>=2 for r in m)
split=readj(O/'checks/split_integrity.json')
assert all(v['parent_overlap']==v['scaffold_overlap']==v['canonical_overlap']==0 for v in split['panels'].values())
assert all(digest(f)==h for f,h in split['sources'].items())
assert listed(O/'INPUT_MANIFEST.csv')[:256]==m
for r in listed(O/'INPUT_MANIFEST.csv'):
 assert r['input_sha']==digest(O/'inputs'/(r['id']+'.pt'))
 if r['split']=='test':assert r['frame_sha']==digest(O/'frames'/(r['id']+'.pt'))
p={k:old[k] for k in ['calibration','engineering','seeds','scale','allocation','bootstrap','assets']}
a,b,d='OLD18_ORIG','OLD18_TREE','OLD18_TREE_RW_UNCOND'
trig='OLD18_TREE_RW_TRIG'
p.update(arms=[a,b,d],reports=[a,b,d,trig],test=[int(r['id']) for r in m],planned=768,
 panels='Same 91,146 complex pool. Exclude every matched ID and achiral Murcko scaffold. Buckets 8,9. SHA256 tuple fresh-tree-rewind-161256 then example-67513. Only N>=2. No exposure selection.',
 manifest_sha256=digest(O/'test_manifest.csv'),integrity=digest(O/'checks/split_integrity.json'),
 precision='deterministic FP32 no TF32. Frozen C0, native EMA, r7.2-port-repaired. No training or repairs',
 streams='core.sid v1 / id / REAL_START / seed / original step / prior, connection_frame, native_frame, reverse. Shared sample_ref stored once. Use original suffix indices.',
 baseline='original select including 4 aromatic attempts, final decoder D >=0',
 tree='archived forest >=-4.59511985 during motion, T1 >=0 readout, exact pattern DP, no cycles',
 rewind='TREE connected buildable terminal, bit identical T,R, locked edges, exact rematch. Native OLD18 suffix including original noise.',
 policy='Simulate TRIG from same suffix. Eligible and !success only. Keep rewound success else larger min_nonbond_A. No nonbond pairs means infinity. Keep first pass on ties or missing refinement.',
 primary='Frozen assess.quality. physical=valid connected nonempty absolute collision region. All 768, failure incl disconnected scored zero. Preserve unmasked raw quality. Motion attribution re-score rewind coordinates using first pass assignment.',
 boot='numpy default_rng(81271), 10000 percentile 95% cluster resamples by sorted parent, all seeds together',
 comparisons=[[b,a],[d,b],[d,a],[trig,a],[trig,b]],strata=['all','2-3','4-6','7+','C0_hit','C0_miss'],
 promotion='TRIG vs ORIG primary. Require positive lower bounds for success and physical in all, 7+ and C0_miss, no systematic region loss (upper bound <0 on raw region), no hard incident. Empty subgroup not estimable and blocks promotion.',
 guards=digest(O/'GEOMETRY_GUARDS.json'),execution='one GPU, four spawn workers, maximum four, OOM bisect, halt and snapshot on hard incident. Six training regression first.',
 diagnostics='Unconditional severity bins [0,.8,1.1,1.45,1.6). Dead component lacks any capacity + DP feasible bridge at any score, with fixed existing edges. Separate capacity and pattern causes. Drift on paired outputs.',
 grids={})
for arm in p['arms']:
 g=copy.deepcopy(old['grids']['OLD18_RW_T15_ORIGNOISE'])
 if arm!=d:g.update(start=0,refresh=list(range(0,17,2)))
 g.update(base=b if arm==d else 'prior',origin=b if arm==d else 'sample_ref')
 p['grids'][arm]=g
assert p['seeds']==[14317,28109,46703] and p['scale']==2.7
dump(O/'PROTOCOL.json',p)
names=['start.sh','execute.sh','PROTOCOL.json','ENVIRONMENT.json','ASSETS.json','GEOMETRY_GUARDS.json','CONFIG_FROZEN.yaml','INPUT_MANIFEST.csv','test_manifest.csv','checks/split_integrity.json']
names+=sorted('code/'+f.name for f in (O/'code').glob('*.py'))
files={k:digest(O/k) for k in names}
dump(O/'FROZEN.json',files)
files['FROZEN.json']=digest(O/'FROZEN.json')
dump(O/'TEST_LOCK.json',dict(files=files,clock=time.strftime('%F %T %z'),parents=256,per_arm=768))
note('开封前锁定清单、三条推理路径、两种精修统计、五项配对对比与晋级条件。锁文件 SHA256 '+digest(O/'TEST_LOCK.json'))
progress('LOCKED')
