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
 assert digest(O/"code"/p)==digest(H.parents[1]/"tree_open_guard_dev/run_152556/code"/p)
for f,h in env['source_sha256'].items():assert digest(f)==h,f
for f,h in readj(O/'ASSETS.json')['assets'].items():assert digest(f)==h,f
for k in ['torch','numpy','rdkit','scipy']:assert env[k]==globals()[k].__version__
env.update(local_git=None,base_run=rel(W),archive_commit=None,observed='2026-12-16 16:17 +0800 physical 0, 1/81920 MiB, no processes, UUID checked at launch and in every worker',archive={str(f):digest(f) for f in [W/'PROTOCOL.json',W/'code/rewind.py',H/'code/runpath.py',F/'code/pathway.py']})
dump(O/'ENVIRONMENT.json',env)
audit=readj(O/'tmp/internal.json')
audit['external']=readj(O/'tmp/external.json')
dump(O/'checks/unseen_audit.json',audit)
split=readj(O/'checks/split_integrity.json')
assert all(digest(f)==h for f,h in split['sources'].items())
m=listed(O/'test_manifest.csv')
assert len(m)==100 and len({r['id'] for r in m})==100
for r in listed(O/'INPUT_MANIFEST.csv'):
 assert r['input_sha']==digest(O/'inputs'/(r['id']+'.pt'))
 if r['split']!='train':assert r['frame_sha']==digest(O/'frames'/(r['id']+'.pt'))
p={k:old[k] for k in ['calibration','engineering','seeds','scale','allocation','bootstrap','assets']}
o,b,c='OLD18_ORIG','OLD18_TREE','OLD18_TREE_OPEN'
u,v,t,w=b+'_UNCOND',c+'_UNCOND',b+'_TRIG',c+'_TRIG'
p.update(arms=[o,b,c,u,v],reports=[o,b,c,u,v,t,w],test=split['scopes']['OFFICIAL_ALL_MULTI']['ids'],singles=split['singles'],planned=219,
 scopes=list(split['scopes']),panels='Official 100. All supported N>=2. Singles in separate wave. Strict excludes union of all logged parents and all achiral Murcko matches. Canonical parent clusters.',
 manifest_sha256=digest(O/'test_manifest.csv'),integrity=digest(O/'checks/split_integrity.json'),
 precision='deterministic FP32 no TF32. Frozen C0, native EMA, r7.2-port-repaired. No training or repairs',
 streams='core.sid v1 / official id / REAL_START / seed / original step / prior, connection_frame, native_frame, reverse. Shared sample_ref stored once. Original suffix indices.',
 baseline='original select including 4 aromatic attempts, final decoder D >=0',
 tree='archived forest and forest_open >=-4.59511985 during motion, T1 >=0 readout, exact pattern DP, no cycles',
 rewind='Connected buildable terminal, bit identical T,R, locked edges, exact rematch. Native OLD18 suffix including original noise.',
 policy='TRIG simulated from same suffix. Eligible and !success only. Keep rewound success else larger min_nonbond_A. No nonbond pairs means infinity. Keep first pass on ties or missing refinement.',
 primary='Frozen assess.quality. physical=valid connected nonempty absolute collision region. All 219, failure incl disconnected scored zero. Preserve unmasked raw quality. Motion attribution re-score rewind coordinates using first pass assignment.',
 boot='numpy default_rng(81271), 10000 percentile 95% cluster resamples by sorted canonical parent, all seeds together',
 comparisons=[[w,o],[v,o],[t,o],[c,o],[b,o],[w,t],[c,b],[v,c],[w,c],[u,o],[t,b],[u,b]],strata=['2-3','4-6','7+'],
 promotion='Primary OPEN_TRIG, comparator TREE_TRIG. Each family must have TRIG and UNCOND both beat ORIG on both physical and success: strict net>0, all multi lower paired 95%>0 and every seed net>0 on all multi. No hard stop and no systematic region loss (raw_region_ok paired upper<0 on either panel). Deployed TRIG cost <=1.15x ORIG multi wave wall, estimated by first wave + unconditional suffix wave x fraction of worker pack-share seconds triggered. If both pass select highest strict TRIG success then strict physical then all success then all physical then OPEN. No other promotion; no re-tuning.',
 guards=digest(O/'GEOMETRY_GUARDS.json'),execution='one GPU, four spawn workers, maximum four, OOM bisect, halt and snapshot on hard incident. Six training regression first.',
 diagnostics='Severity bins [0,.8,1.1,1.45,1.6). Dead component lacks any capacity + DP feasible bridge at any score, with fixed existing edges. Drift on paired outputs.',
 grids={})
assert p['planned']==len(p['test'])*3
for arm in p['arms']:
 g=copy.deepcopy(old['grids']['OLD18_RW_T15_ORIGNOISE'])
 src={u:b,v:c}.get(arm)
 if not src:g.update(start=0,refresh=list(range(0,17,2)))
 g.update(base=src or 'prior',origin=src or 'sample_ref')
 p['grids'][arm]=g
assert p['seeds']==[14317,28109,46703] and p['scale']==2.7
dump(O/'PROTOCOL.json',p)
names=['start.sh','execute.sh','PROTOCOL.json','ENVIRONMENT.json','ASSETS.json','GEOMETRY_GUARDS.json','CONFIG_FROZEN.yaml','INPUT_MANIFEST.csv','test_manifest.csv','checks/split_integrity.json','checks/unseen_audit.json']
names+=sorted('code/'+f.name for f in (O/'code').glob('*.py'))
for f in (O/'code').glob('*.py'):compile(f.read_text(),str(f),'exec')
files={k:digest(O/k) for k in names}
dump(O/'FROZEN.json',files)
files['FROZEN.json']=digest(O/'FROZEN.json')
dump(O/'TEST_LOCK.json',dict(files=files,clock=time.strftime('%F %T %z'),scopes=split['scopes'],per_arm=219,singles_per_arm=12))
note('开封前锁定官方清单、五条物理路径、两套触发策略、对比与晋级条件。每组 219 条多片段、12 条单片段另报。严格双未见 17 父体。锁文件 SHA256 '+digest(O/'TEST_LOCK.json'))
progress('LOCKED')
