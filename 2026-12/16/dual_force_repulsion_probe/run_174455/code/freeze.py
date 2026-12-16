from common_io import *
import shutil,torch,numpy,scipy,rdkit
assert not (O/'PROTOCOL.json').exists()
env=readj(DEV/'ENVIRONMENT.json')
env['source_sha256']={f:h for f,h in env['source_sha256'].items() if f.endswith('.py')}
for f,h in env['source_sha256'].items():assert digest(f)==h,f
for k in ['torch','numpy','scipy','rdkit']:assert env[k]==globals()[k].__version__
assets=readj(DEV/'ASSETS.json')
assets['assets']={f:h for f,h in assets['assets'].items() if not f.endswith(('PARENT_HISTORY.csv','INPUT_MANIFEST.csv','freeze.sha256'))}
for f,h in assets['assets'].items():assert digest(f)==h
dump(O/'ASSETS.json',assets)
for f in ['INPUT_MANIFEST.csv','CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json']:
 assert digest(O/f)==digest(H/f)==digest(DEV/f)
for f in ['tree_decode.py','tree_dp.py']:assert digest(O/'code'/f)==digest(DEV/'code'/f)
x=readj(H/'PROTOCOL.json');y=readj(DEV/'PROTOCOL.json')
for k in ('first32','next96','seeds','scale','allocation','calibration','priors'):assert x[k]==y[k]
dev=[r for r in listed(O/'INPUT_MANIFEST.csv') if r['split']=='dev']
assert len(dev)==len({v['parent'] for v in dev})==128 and [int(v['id']) for v in dev]==x['first32']+x['next96']
assert x['seeds']==[14317,28109,46703]
(O/'prior').mkdir(exist_ok=True)
for r in dev:
 assert digest(PREV/'inputs'/(r['id']+'.pt'))==r['input_sha']
 for sd in x['seeds']:
  f='{}_{}.pt'.format(r['id'],sd)
  assert digest(DEV/'prior'/f)==x['priors'][f]
  shutil.copyfile(DEV/'prior'/f,O/'prior'/f)
assert len(list((O/'prior').glob('*.pt')))==384
env.update(base_run=[rel(H),rel(DEV)],observed=(O/'checks/gpu0.txt').read_text(),cuda_visible_devices='0',archive_commit=None,local_git=None)
dump(O/'ENVIRONMENT.json',env)
p={k:x[k] for k in ('first32','next96','seeds','scale','allocation','calibration','priors','old_protocol','reference_sha')}
p['allocation']['name']='NVIDIA A100-SXM4-80GB'
assert p['allocation']['uuid'] in env['observed']
p['arms']=['R_ZERO']+variants('R')+variants('P')
p['grids']={a:dict((x['grids']['edm'] if a=='R_W2_MAIN' else y['grids'][NEW]) if a.endswith('MAIN') else y['grids'][NRW],start=0 if a.endswith('MAIN') else 8) for a in p['arms']}
p.update(archive={str(r/k):digest(r/k) for r in [H,DEV] for k in ['SAMPLES.sha256','PROTOCOL.json','PERFORMANCE.csv','PER_TRAJECTORY_RESULTS.csv']},
 basis='128 dev x 3 paired. Archive REF25_REFRESH_T, OLD18_TREE_OPEN, OLD18_TREE_OPEN_RW. R_ZERO is matched zero-force 9-step T15 control. P zero control is archive. W1 and W2 suffix lock connected terminal E, Tree DP rematches. W2 R uses the exact dev reference tree from the start. W2 P uses current provisional OPEN forest, rebuilt at original refresh steps; no reference. Cross-component graph distance infinity.',
 force='All real ligand atom pairs across fragments. Whole graph skip <=2; cutoffs 2.2,2.6 A. Native pseudoforce gain per A = real atom median times [0.25,0.75,1.5]. Cap pooled p90. Calibration k=8 from first32 archived connected endpoints, first 8 per source plus two first distinct closest contact examples. W2 mild both passes starts at t<=.35.',
 gain_multipliers=[.25,.75,1.5],caps=dict(translation_A=.2,rotation_rad=.12),precision='FP32 deterministic TF32 off. No training, coordinate repair or clipping.',
 selection='First32 both sources pooled W1 gains: maximize complete successes, then physical, then nonbond, then milder. W2 only mild. Never tune on next96. Separate next96. Both stages retain all failures. Report success and physical plus component checks as archived. Missing output zero, pred_MAE pairwise complete.',
 trigger='Quality rule run_152556. Only connected failures. Adopt success else strictly larger min_nonbond, retain original on ties. Disconnected suffix counts failure.',
 bootstrap='Numpy default_rng(81271) 10000 cluster draws with replacement, sorted parents, all 3 seeds. Side effects on matched observed coordinates. Time apportioned pack seconds to strata; archived and measured flagged.')
dump(O/'PROTOCOL.json',p)
note('锁定开发面板、归档先验、W1 三档与 W2 温和档、标定公式、安全上限及选择顺序。全程仅限物理 0。')
progress('FROZEN_PROTOCOL')
