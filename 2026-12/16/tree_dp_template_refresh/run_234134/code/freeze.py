from common_io import *
import torch,rdkit,scipy,numpy as np
assert not (O/'FROZEN.json').exists()
hist=readj(H/'PROTOCOL.json');source=readj(H/'ENVIRONMENT.json')
ids=hist['first32']+hist['next96'];seeds=hist['seeds']
rows=listed(O/'INPUT_MANIFEST.csv')
assert len(set(r['parent'] for r in rows if r['split']=='dev'))==len(ids)==128
assert [int(r['id']) for r in rows if r['split']=='dev']==ids
assert all(r['split'] in ('dev','train') for r in rows)
assert seeds==[14317,28109,46703]
for p in ('INPUT_MANIFEST.csv','GEOMETRY_GUARDS.json','CONFIG_FROZEN.yaml','PROTOCOL.json','ASSETS.json'):
 assert digest(H/p)==readj(H/'FROZEN.json')[p]
for path,h in source['source_sha256'].items():
 if 'test/' not in path or 'native_condition_joint_retest/' in path:assert digest(path)==h,path
assets=readj(O/'ASSETS.json')
assets['assets']={k:v for k,v in assets['assets'].items() if '/test/' not in k}
dump(O/'ASSETS.json',assets)
env=dict(uuid=hist['allocation']['uuid'],physical=0,logical='cuda:0',hardware='A100-SXM4-80GB, MIG disabled',torch=torch.__version__,cuda=torch.version.cuda,rdkit=rdkit.__version__,scipy=scipy.__version__,numpy=np.__version__,python=sys.version,source_sha256=source['source_sha256'],local_git=None,archive='89857e539233bf1757e59718d13008a6b4157924bca33e54cff9bc25bf833eee',observed='physical 0 no processes, 1 MiB used')
dump(O/'ENVIRONMENT.json',env)
gr=hist['grids']
gr['n01']=dict(gr['edm'],noise=(torch.linspace(.1**.5,0,25)**2).tolist())
t=(1+torch.arange(50)/49*(.001**(1/3)-1))**3
old=torch.tensor(gr['old']['time'][:-1])
ix=[int((old-v).abs().argmin()) for v in t[:-1]]
refresh=[int((t[:-1]-gr['edm']['time'][k]).abs().argmin()) for k in gr['edm']['refresh']]+[48]
assert len(set(refresh))==len(refresh)
gr['fifty']=dict(time=t.tolist(),noise=(torch.linspace(.1**.5,0,50)**2).tolist(),dt=(t[:-1]-t[1:]).tolist(),terminal=49,refresh=refresh,guard_phase=[gr['old']['guard_phase'][i] for i in ix],guard_old_k=ix)
A,B,C,F='OLD18_TREE EDM25_TREE LOCK_E_REFRESH_T REF25_REFRESH_T'.split()
proto=dict(old_protocol=digest(H/'PROTOCOL.json'),archive=rel(H),assets=assets,arms=[A,B,C,F],grids=gr,
 original='OLD18_ORIG and EDM25_ORIG recheck saved sample_ref, all original raw metrics and motion clocks; REF25_ORIG for diagnostics only',
 T1='score>=0, acyclic and exact template feasibility',T2='continue T1 order to -4.59511985, no extra motion',provisional='forest to join floor, <=4 aromatic retries only on motion, never on fixed endpoints',
 locks='C uses eligible B T1 only. F receives reference endpoint indices only. Predict current templates from k0 and each time-mapped refresh and terminal.',
 offline='original; fixed-endpoint terminal C0 logit optimum; maximum number of joint length-target and direction passing edges, then exact maximin evaluated cosine via threshold feasibility. Also separate direction-only ceiling. Exact cut conditioning for cycles.',
 gate0='CPU 64 random small trees and real brute-force, reference coverage and build, archived endpoint and quality verification, original input bytes, forward on CPU only',
 gate1='6 engineering cases before full paired panel. Strict occupancy and physical guards, no reference repair',
 gate2='REF25_REFRESH_T N>=7 physical <0.70 or collision_ok <0.75 triggers paired reference noise then 50 points and lower t_min together; 102 per arm',
 comparisons=[[B,'EDM25_ORIG'],[A,'OLD18_ORIG'],[C,B],[B,A],[F,'REF25_ORIG'],[F,C],[B,'OLD18_ORIG'],[C,'OLD18_ORIG']],
 bootstrap={'draws':10000,'seed':81271,'unit':'parent'},reference_sha=digest(H/'checks/reference_endpoints.json'),
 scale=hist['scale'],calibration=hist['calibration'],first32=hist['first32'],next96=hist['next96'],seeds=seeds,engineering=hist['engineering'],
 allocation=hist['allocation'],config=hist['config'],priors={p.name:digest(p) for p in sorted((H/'prior').glob('*.pt'))})
assert len(proto['priors'])==390
dump(O/'PROTOCOL.json',proto)
files=[O/p for p in ['start.sh','ASSETS.json','PROTOCOL.json','ENVIRONMENT.json','CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','INPUT_MANIFEST.csv']]+list((O/'code').glob('*.py'))
dump(O/'FROZEN.json',{str(p.relative_to(O)):digest(p) for p in files})
note('冻结开发面板 128×3、工程 6 例、原始 prior 与外生流。先在 CPU 完成精确性与离线复核。含环锁图仅离线作割边方向枚举，不拆除端点。T2 补桥下限 −4.59511985。阶段二严格按 102 条上 physical <70% 或 collision_ok <75% 触发。50 点同时降低 t_min，单列组合变化。')
print(refresh,gr['fifty']['time'][-1])
