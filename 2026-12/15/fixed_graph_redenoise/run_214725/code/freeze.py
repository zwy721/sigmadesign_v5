"""Lock input set and extract the native EDM grid from the pinned sampler before any predictions."""
from common_io import *
import ast,torch,yaml,rdkit,subprocess,collections
from device import verify_gpu
def gpuq(q):return subprocess.check_output(['nvidia-smi','-i','0',q,'--format=csv'],text=True)
assert not (O/'FROZEN.json').exists()
procs=gpuq('--query-compute-apps=pid,process_name,used_memory')
free,total=verify_gpu()
assert free>total*.85
env=dict(physical=0,logical='cuda:0',uuid=os.environ['CUDA_VISIBLE_DEVICES'],python=sys.version,executable=sys.executable,
         cuda=torch.version.cuda,torch=torch.__version__,rdkit=rdkit.__version__,synchronized=True,
         hardware=gpuq('--query-gpu=index,name,uuid,pci.bus_id,memory.total,memory.free,mig.mode.current,utilization.gpu,driver_version'),
         visible_processes_before_probe=procs,free_bytes=free,torch_bytes=total,affinity=sorted(os.sched_getaffinity(0)),clock=time.strftime('%F %T %z'))
print(env['hardware'],env['visible_processes_before_probe'])
prev=readj(PREV/'PROTOCOL.json')
for p,h in readj(PREV/'FROZEN.json').items():
 if p!='SPLITS.csv':assert digest(PREV/p)==h
assert digest(O/'GEOMETRY_GUARDS.json')==prev['geometry_guards_sha']
oldcfg=readj(O/'CONFIG_FROZEN.yaml')
seeds=prev['eval_seeds'];assert seeds==[14317,28109,46703]
eng=[[100938,15511],[104008,15511],[100921,15511],[138221,15511],[150279,37003],[195216,37003]]
m={int(r['id']):r for r in listed(PREV/'train_manifest.csv')}
dev=[i for i,r in m.items() if r['split']=='dev']
assert len(dev)==len({m[i]['parent'] for i in dev})==128
assert min(int(m[i]['N']) for i in dev)>=2
assert all(m[i]['split']=='train' for i,k in eng) and any(int(m[i]['mono']) for i,k in eng)
gr=collections.defaultdict(list)
for i in dev:gr[strata(int(m[i]['N']))].append(i)
quota={g:len(v)//4 for g,v in gr.items()}
for g in sorted(gr,key=lambda g:(-len(gr[g])%4 if len(gr[g])%4 else 4,g))[:32-sum(quota.values())]:quota[g]+=1
order=lambda i:side('C0-redenoise-v1/'+m[i]['parent'])
pilot=sorted([i for g,v in gr.items() for i in sorted(v,key=order)[:quota[g]]],key=order)
assert len(pilot)==32
rest=sorted(set(dev)-set(pilot),key=order)
manifest=[]
for i in pilot+rest+[i for i,k in eng]:
 r=m[i].copy();assert digest(PREV/'inputs'/f'{i}.pt')==r['input_sha']
 r.update(panel='first32' if i in pilot else 'next96' if i in rest else 'engineering',stratum=strata(int(r['N'])),
          seeds=','.join(map(str,seeds)) if i in dev else str(dict(eng)[i]))
 manifest.append(r)
export(O/'INPUT_MANIFEST.csv',manifest)
cfg=O/'official/base.yaml';src=O/'official/sampling.py'
def blob(p):
 b=p.read_bytes();return hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
assert blob(cfg)=='4842e1d1ebf542422c2b928d343f76d216574944' and blob(src)=='c7aee42f7ee7544fe181f611ad2f66f2a6001e8d'
par=yaml.safe_load(cfg.read_text())['diffusion']
sampler=next(n for n in ast.parse(src.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='sampler')
args=dict(zip([a.arg for a in sampler.args.args][-len(sampler.args.defaults):],sampler.args.defaults))
par['t_max']=ast.literal_eval(args['t_max'])
assert par==dict(num_steps=25,t_min=.005,t_max=1.,rho=3.,noise_scale=0.,noise_decay=2.,discretization='edm',solver='euler',use_true_scores=False,verbose=False)
# Only the exact three statements for step_indices, discretization and noise_scales.
from types import SimpleNamespace
body=sampler.body
i=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='step_indices')
block=ast.Module(body[i:i+2]+[next(n for n in body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='noise_scales')],type_ignores=[])
assert 'noise_scales =' in ast.unparse(block)
g=dict(torch=torch,batch=SimpleNamespace(x=torch.zeros(1,device='cuda:0')),**par)
exec(compile(block,str(src),'exec'),g)
new=g['timesteps'].cpu();noise=g['noise_scales'].cpu()
old=torch.linspace(1.,.001,18)**3;ns=torch.linspace(.1**.5,0.,18)**2
assert old.tolist()==prev['time'] and ns.tolist()==prev['noise']
assert new.dtype==torch.float32 and len(new)==25 and (new[:-1]>new[1:]).all() and not noise.any()
ix=oldcfg['refresh_steps']
def nearest(v):return int(torch.argmin(abs(old[:-1]-v)))
def phase(i):return next(j for j,(a,b) in enumerate(prev['calibration']['phases']) if a<=i<=b)
# Ordered minimum-L1 projection onto distinct, pre-motion times with k0 pinned.
dp={0:(0.,[0])}
for j in ix[1:]:
 dp={k:min((d+abs(float(new[k])-float(old[j])),l+[k]) for a,(d,l) in dp.items() if a<k) for k in range(min(dp)+1,24)}
err,rx=min(dp.values())
def grid(t,n,refresh):
 return dict(time=t.tolist(),noise=n.tolist(),dt=(t[:-1]-t[1:]).tolist(),refresh=refresh,terminal=len(t)-1,
             guard_phase=[phase(nearest(v)) for v in t[:-1]],guard_old_k=[nearest(v) for v in t[:-1]])
grids=dict(old=grid(old,ns,ix),edm=grid(new,noise,rx))
export(O/'REFRESH_MAP.csv',[dict(old_k=i,old_t=float(old[i]),edm_k=k,edm_t=float(new[k]),abs_dt=abs(float(new[k])-float(old[i]))) for i,k in zip(ix,rx)])
print('grids',grids,'stratification',quota,'dev',[(k,len(v)) for k,v in gr.items()])
arms=['OLD18','EDM25','LOCK25','UPDATE25']
oldcfg.update(arms=arms,sampler='Grids and per-arm refresh in PROTOCOL.json, SCALE 2.7 A/native unit',sampling='sample_ref once per job. Old 17 Euler moves, EDM 24. No extra forces or repair.',refresh_steps=ix,edm_refresh=rx,official_diffusion=par)
dump(O/'CONFIG_FROZEN.yaml',oldcfg)
git=subprocess.run(['git','rev-parse','HEAD'],text=True,capture_output=True)
sig=Path(os.environ['SIGMADESIGN_ROOT'])/'upstream/SigmaDock/src/sigmadock'
sources=[*sorted((D/'scripts').glob('*.py')),PREV/'code/roll.py',PREV/'code/engine.py',PREV/'PROTOCOL.json',Path('experiments/2026-12/14/independent_system_audit/shared.py'),Path('experiments/2026-12/13/edge_score_calibration/scripts/logit_d.py'),*Path('sigmadesign5').rglob('*.py'),*sig.rglob('*.py')]
env.update(local_git=git.stdout.strip() or None,git_error=git.stderr.strip(),prior_run_public_reference='e489993144950fcba24a92632650ed3dcfcf5e134e8ba969ad40525cd2bf7886',source_sha256={rel(p):digest(p) for p in sources if p.is_file()})
dump(O/'ENVIRONMENT.json',env)
proto=dict(prior_run=rel(PREV),prior_protocol=digest(PREV/'PROTOCOL.json'),base_D=prev['base_D'],assets=readj(O/'ASSETS.json')['assets'],
 official=dict(repo='alvaroprat97/sigmadock',commit='64c7e84608a46eb6bcd82353465c72bf4f919e2d',config_blob=blob(cfg),sampler_blob=blob(src),diffusion=par,extracted=ast.unparse(block)),
 scale=prev['scale'],calibration=prev['calibration'],allocation=dict(uuid=env['uuid'],physical=0,logical='cuda:0'),seeds=seeds,
 engineering=eng,first32=pilot,next96=rest,stratification='by N, largest remainder, SHA256 C0-redenoise-v1/parent',arms=arms,
 grids=grids,refresh_mapping='pinned first, strict increasing k < terminal, minimum sum absolute t gap',guard_mapping='nearest old pre-move time, same thresholds and 3-step persistent test',
 adapter='Inference uses v5 pocket, body IDs, native relative distances, same masks, low-rank projection, FP32 and frozen C0. No true score or reference geometry.',
 paired='saved sample_ref from OLD18 prior per id and seed for all arms, frames and reverse via previous sid streams',
 eligibility='Only connected buildable EDM25 c can start either second pass. Missing/disconnected/incompatible = failure (zero additional motion), no replacement. Also report same eligible subset for all.',
 inference=['OLD18 as in previous C0-DYNAMIC','EDM25 same selector, time-mapped', 'LOCK25 exact EDM25 c every step and terminal','UPDATE25 exact same c through first interval then native refresh and free terminal decoder_D'],
 readout='free c on 1,2,4. fixed graph on 3. Also evaluate last motion graph on same coordinates. No oracle for main arms.',
 diagnostic='Only if LOCK25 has substantial unexplained failures. Exact reference index pairs only, SINGLE. Same frozen template scores from EDM25 c, use same decoder with masked support, require all edges, no pose or target answers.',
 resampling=dict(cluster='parent with all 3 seeds',draws=10000,seed=81271,comparisons=[[2,1],[3,2],[3,4]]),
 primary='unmodified assess.quality success, planned denominator incl all paths',physical='all atoms, sanitized, connected, nonempty, 1.10..2.0 A, collision_ok, region_ok',config=oldcfg)
dump(O/'PROTOCOL.json',proto)
files=['ASSETS.json','GEOMETRY_GUARDS.json','ENVIRONMENT.json','PROTOCOL.json','CONFIG_FROZEN.yaml','REFRESH_MAP.csv','INPUT_MANIFEST.csv','official/base.yaml','official/sampling.py','code/freeze.py','code/common_io.py','start.sh']
dump(O/'FROZEN.json',{p:digest(O/p) for p in files})
progress('FROZEN',n=128,eng=len(eng),seeds=seeds)
