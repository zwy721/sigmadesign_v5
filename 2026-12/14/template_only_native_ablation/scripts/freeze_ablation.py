"""Freeze exactly the baseline panel. Never build a new sampling split."""
import os, sys, platform, hashlib, json, csv, collections
from pathlib import Path
from importlib import metadata

out=Path(os.environ['OUT'])
base=Path(os.environ['BASE'])
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def lock(p,v):
    if p.exists():assert read(p)==v,p
    else:p.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n')

for name,digest in read(base/'FROZEN.json').items():assert sha(base/name)==digest
for name,digest in read(base/'RUNTIME_LOCK.json').items():
    assert sha(base/('scripts/'+name if name!='run.sh' else name))==digest
for name in ('ASSETS.json','INPUT_MANIFEST.csv'):
    if not (out/name).exists():(out/name).write_bytes((base/name).read_bytes())
    assert sha(out/name)==sha(base/name)
for path,digest in read(out/'ASSETS.json')['assets'].items():assert sha(path)==digest,path
for r in csv.DictReader(open(base/'SOURCE_COMPARISON.csv')):
    assert sha(r['file'])==r['actual'],r['file']
old=read(base/'CONFIG_FROZEN.yaml')
cfg=read(out/'CONFIG_FROZEN.yaml')
for k in ['seeds','development','sampler','final','precision','metrics_v1','init_mode','refresh_steps','provisional','targets','sampling']:
    assert old[k]==cfg[k],k
assert cfg['arms']==['PRED_FIXED','PRED_TEMPLATE_ONLY','PRED_DYNAMIC']
rs=list(csv.DictReader(open(out/'INPUT_MANIFEST.csv')))
assert collections.Counter((r['split'],int(r['N'])>1) for r in rs)=={('DEV',True):10,('MAIN',True):60,('MAIN',False):4}
assert len({r['id'] for r in rs})==74
assert not {r['parent'] for r in rs if r['split']=='DEV'}&{r['parent'] for r in rs if r['split']=='MAIN'}
jobs=[(r['split'],r['id'],str(seed),arm) for r in rs for seed in cfg['seeds'] for arm in cfg['arms']]
path=out/'TASKS.csv'
if not path.exists():
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['split','id','seed','arm']);w.writerows(jobs)
assert [tuple(t) for t in list(csv.reader(open(path)))[1:]]==jobs
refs=['CONFIG_FROZEN.yaml','ASSETS.json','INPUT_MANIFEST.csv','REPORT_ZH.md','NATIVE_CONDITION_CONTRACT.md','PER_TRAJECTORY_RESULTS.csv','RUNTIME_LOCK.json','FROZEN.json','ARTIFACTS.sha256','SOURCE_COMPARISON.csv']
lock(out/'BASELINE.json',dict(path=str(base),files={p:sha(base/p) for p in refs},scripts=read(base/'RUNTIME_LOCK.json')))
lock(out/'FROZEN.json',{n:sha(out/n) for n in ['CONFIG_FROZEN.yaml','INPUT_MANIFEST.csv','ASSETS.json','TASKS.csv','BASELINE.json']})
device=out/'checks/device.json'
if device.exists() and not (out/'ENVIRONMENT.json').exists():
    lock(out/'ENVIRONMENT.json',dict(python=sys.version,platform=platform.platform(),device=read(device),
        versions={k:metadata.version(k) for k in ('torch','torch-geometric','numpy','rdkit','scipy','e3nn')},
        assets=read(out/'ASSETS.json'),frozen=read(out/'FROZEN.json'),git='local Git metadata unavailable; baseline and runtime identified by content hash',
        baseline_reference='https://github.com/zwy721/sigmadesign_v5/tree/8eeb8c37762e3a1ff098249f17f96495a9204a00b6b8bafe1aeae985e1f51ac4/2026-12/14/native_condition_joint_retest',
        precision=cfg['precision'],deterministic=True,cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'],sampling=cfg['sampler'],seeds=cfg['seeds'],scheduler=cfg['bench']))
print('Frozen',len(jobs),'trials. Manifest',sha(out/'INPUT_MANIFEST.csv'))
