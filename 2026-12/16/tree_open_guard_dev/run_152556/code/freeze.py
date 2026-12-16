from common_io import *
import shutil,torch,rdkit,scipy,numpy
from collections import Counter
assert not (O/'PROTOCOL.json').exists()
progress('PREPARE')
env=readj(W/'ENVIRONMENT.json')
for f,h in env['source_sha256'].items():assert digest(f)==h,f
for k in ['torch','numpy','rdkit','scipy']:assert env[k]==globals()[k].__version__
for f,h in readj(O/'ASSETS.json')['assets'].items():assert digest(f)==h
for f in ['INPUT_MANIFEST.csv','CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','ASSETS.json']:
 assert digest(O/f)==digest(H/f)==digest(W/f)
assert (O/'code/tree_decode.py').read_bytes().startswith((H/'code/tree_decode.py').read_bytes())
assert digest(O/'code/tree_dp.py')==digest(H/'code/tree_dp.py')
x=readj(H/'PROTOCOL.json');y=readj(W/'PROTOCOL.json')
for k in ('first32','next96','seeds','engineering','scale','allocation','calibration'):assert x[k]==y[k]
rows=listed(O/'INPUT_MANIFEST.csv')
dev=[v for v in rows if v['split']=='dev']
assert len({r['parent'] for r in dev})==len(dev)==128
assert [int(v['id']) for v in dev]==x['first32']+x['next96']
assert x['seeds']==[14317,28109,46703]
for v in rows:
 assert v['split'] in ('dev','train')
 assert digest(PREV/'inputs'/(v['id']+'.pt'))==v['input_sha']
pairs=[(int(v['id']),sd) for v in dev for sd in x['seeds']]+x['engineering']
for i,sd in pairs:
 name=f'{i}_{sd}.pt'
 assert digest(F/'prior'/name)==x['priors'][name]
 shutil.copyfile(F/'prior'/name,O/'prior'/name)
 assert digest(O/'prior'/name)==x['priors'][name]
assert len(pairs)==len(x['priors'])==390
# Read only the requested dead-end pattern categories. No IDs, structures or inference outputs.
modes=Counter((v['sizes'],v['capacity'],v['patterns']) for v in listed(H.parents[1]/'fresh_holdout_tree_rewind/run_131425/checks/closed_components.csv') if v['all_blocked']=='1')
assert sum(modes.values())==55
export(O/'checks/modes.csv',[dict(sizes=a,capacity=b,patterns=c,count=n) for (a,b,c),n in sorted(modes.items())])
env.update(base_run=[rel(H),rel(W)],observed='A100 physical 0, 1/81920 MiB MIG off, verify UUID on launch',archive_commit=None,local_git=None)
dump(O/'ENVIRONMENT.json',env)
p={k:x[k] for k in ['assets','scale','calibration','first32','next96','engineering','allocation','bootstrap','priors','old_protocol','seeds']}
g=x['grids']['old'];g.update(start=0,forward=False)
h=y['grids'][ORW]
assert all(g[k]==h[k] for k in ['time','noise','dt','guard_phase'])
assert h['start']==8 and g['refresh']==list(range(0,17,2)) and h['refresh']==list(range(8,17,2))
p.update(arms=[NEW,NRW],grids={NEW:g,NRW:h},archived=[BASE,ORW],paired='384 planned per arm. Original assess.quality and physical. Unavailable scores zero. TRIG=quality rule of run_113534. Cluster 10000 sorted parents with 3 seeds, NumPy 81271.',
 change='Replace only forest with forest_open. Every component needs one available external bridge after nonfinal merge. Bridge ignores scores but respects bans, residual H and exact DP reassignment. Test only, do not add. No T2. Original provisional floor and terminal >=0, 4 aromatic attempts. No training, force, alignment or repair.',
 reg='381 randomized reference orders and synthetic closed components, all must pass. Six archived training regressions. Keep disconnected without suffix.',
 timing='CPU paired on same saved dev EDM25 logits for timing only, both floors alternating order. GPU same per-panel ordering; compare archived single pass and end to end walls, report incremental cost of increased connectivity.',
 gate='Advance only if lower 95% CI of paired single pass connectivity >0, all three matched physical and success counts strictly higher, no serious incident, no collision_ok drop in matched comparisons, no end-to-end deployment or first-pass wall regression. TRIG wall apportioned by measured pack shares.',
 archives={rel(a/k):digest(a/k) for a in [H,W] for k in ['PROTOCOL.json','PER_TRAJECTORY_RESULTS.csv','SAMPLES.sha256','PERFORMANCE.csv','SUMMARY.csv']})
dump(O/'PROTOCOL.json',p)
note('锁定两轮原始归档、390 份先验、守卫判据、原阈值和旧网格尾噪。完整开发面板共 384 对。只使用指定封闭模式的分量大小与类别构造合成图。')
