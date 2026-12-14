from shared import *
import sys,platform,importlib.metadata as md,subprocess,shutil,time,hashlib
archive=Path('2026-12/14/joint_docking_connection_validation')
audit=base/'14/independent_system_audit'
cfg=read(out/'CONFIG_FROZEN.yaml')
assert not (out/'FROZEN.json').exists()
env=read(archive/'ENVIRONMENT.json')
for k,v in read(archive/'FROZEN.json').items():assert sha(archive/k)==v
for p,h in env['assets'].items():assert sha(p)==h,p
rs=[v for v in csv.DictReader(open(archive/'INPUT_MANIFEST.csv')) if v['dev']=='1' or v['real']=='1']
for r in rs:
 i=int(r['id']);r.pop('mid');r.pop('mid_sha')
 r['split']='DEV' if int(r['dev']) else 'MAIN'
 assert sha(archive/'inputs'/f'{i}.pt')==r['input_sha']
 r['eval_sha']=sha(audit/'layouts'/f'{i}.pt')
 assert int(r['real'])+int(r['dev'])==1
main=[v for v in rs if v['split']=='MAIN'];dev=[v for v in rs if v['split']=='DEV']
assert len(main)==64 and sum(int(v['N'])>1 for v in main)==60 and len(dev)==10
assert set(cfg['development'])=={int(r['id']) for r in dev if int(r['N'])>1}
assert not {v['parent'] for v in main}&{v['parent'] for v in dev}
csvout(out/'INPUT_MANIFEST.csv',rs)
csvout(out/'TASKS.csv',[dict(split=r['split'],id=r['id'],seed=seed,arm=a) for r in rs for seed in cfg['seeds'] for a in cfg['arms']])
assets=env['assets']|{str(archive/'INPUT_MANIFEST.csv'):sha(archive/'INPUT_MANIFEST.csv')}
save(out/'ASSETS.json',dict(assets=assets,library=env['release'],key=env['release_key'],model=env['actual_model']))
def git(args):
 p=subprocess.run(['git']+args,capture_output=True,text=True)
 return p.returncode,p.stdout,p.stderr
commit=git(['rev-parse','HEAD'])
patch=git(['diff','--binary','HEAD'])
(out/'WORKTREE.diff').write_text(patch[1] or patch[2])
changes=[]
for line in (audit/'freeze.sha256').read_text().splitlines():
 h,p=line.split('  ',1)
 if p.endswith('.py'):
  current=sha(p) if Path(p).is_file() else 'missing'
  changes.append(dict(file=p,baseline=h,actual=current,changed=int(h!=current)))
csvout(out/'SOURCE_COMPARISON.csv',changes)
assert not any(r['changed'] for r in changes)
save(out/'ENVIRONMENT.json',dict(commit=commit[1].strip() or None,git_error=commit[2],time=time.time(),root=os.getcwd(),python=sys.version,host=platform.node(),
      dependency_paths={k:str(v) for k,v in paths().items()},versions={k:md.version(k) for k in ['torch','torch-geometric','rdkit','numpy','scipy']},
      allocation=read(out/'checks/device.json'),**read(out/'ASSETS.json')))
save(out/'FROZEN.json',{k:sha(out/k) for k in ('CONFIG_FROZEN.yaml','ASSETS.json','INPUT_MANIFEST.csv','TASKS.csv','SOURCE_COMPARISON.csv')})
print(len(changes),'archived source files verified',len(main),len(dev))
