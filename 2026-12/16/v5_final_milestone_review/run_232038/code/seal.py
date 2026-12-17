from common_io import *
from collections import Counter
import shutil
root=Path(os.environ['ROOT']);M=Path(os.environ['MIRROR'])
A=Path(os.environ['OFF']);B=Path(os.environ['HOLD'])
black=listed(A/'checks/C0_blacklist.csv')
assert len(black)==8358==len({r['parent'] for r in black})
canon={r['canonical'] for r in black};sc={side(r['achiral_murcko'] or '<acyclic>')[:24] for r in black}
assert len(sc)==4644
dev={r['parent'] for r in listed(M/'INPUT_MANIFEST.csv')}
out=[]
for name,p,seals in [('official',A,['ARCHIVE.sha256']),('holdout',B,['DELIVERABLES.sha256','SAMPLES.sha256']),('dev',M,['DELIVERABLES.sha256','SAMPLES.sha256'])]:
 hashes={}
 for f in seals:
  for line in (p/f).read_text().splitlines():
   h,k=line.split('  ',1);k=str(Path(k))
   assert digest(p/k)==h,(name,k)
   hashes[k]=h
 print(name,len(hashes))
 if name=='dev':continue
 q=root/name
 for k in ['prior','samples','shards','checks','logs','structures']:(q/k).mkdir(exist_ok=True)
 for f,h in readj(p/'TEST_LOCK.json')['files'].items():assert digest(p/f)==h,f
 assert readj(p/'OPENED.json')['test_lock']==digest(p/'TEST_LOCK.json')
 for f,h in readj(p/'ASSETS.json')['assets'].items():assert digest(f)==h,f
 d=readj(p/'PROTOCOL.json');seed=d['seeds'];assert seed==[14317,28109,46703]
 assert digest(p/'test_manifest.csv')==d['manifest_sha256']
 manifest=listed(p/'test_manifest.csv');ids=d['test']+d.get('singles',[])
 if p==A:
  assert Counter(r['split'] for r in manifest)=={'test':73,'singles':4,'unsupported':23}
  for r in manifest:
   assert int(r['connector_seen'])==(r['canonical'] in canon)
   assert int(r['scaffold_hit'])==(r['scaffold'] in sc)
  assert [sum(int(r[k]) for r in manifest) for k in d['scopes']]==[17,43,73,30]
  ph={(r['id'],r['seed']):r['sha256'] for r in listed(p/'checks/prior.csv')}
 else:
  assert len({r['parent'] for r in manifest})==256 and not dev&{r['parent'] for r in manifest}
  assert all(r['parent'] in {x['parent'] for x in black} for r in manifest)
  assert all(r['connector_seen']=='1' for r in manifest)
 for key in ['CONFIG_FROZEN.yaml','GEOMETRY_GUARDS.json','ASSETS.json']:shutil.copyfile(p/key,q/key)
 shutil.copyfile(M/'checks/calibration.json',q/'checks/calibration.json')
 rows=[dict(r,panel=r['split'],mono=r.get('mono','0')) for r in listed(p/'INPUT_MANIFEST.csv') if int(r['id']) in ids]
 assert len(rows)==len(ids)==len(set(ids))
 priors={}
 for r in rows:
  i=r['id'];assert list(map(int,r['seeds'].split(',')))==seed
  for folder,check in [('inputs','input_sha'),('frames','frame_sha')]:assert digest(p/folder/(i+'.pt'))==r[check]
  for sd in seed:
   f=f'{i}_{sd}.pt';h=digest(p/'prior'/f)
   assert h==hashes['prior/'+f]
   if p==A:assert ph[i,str(sd)]==h
   priors[f]=h;shutil.copyfile(p/'prior'/f,q/'prior'/f)
 export(q/'INPUT_MANIFEST.csv',rows)
 item=dict(panel=name,seals={f:digest(p/f) for f in seals},files_verified=len(hashes),hashes={k:hashes[k] for k in ['INPUT_MANIFEST.csv','test_manifest.csv','PER_TRAJECTORY_RESULTS.csv','PROTOCOL.json','PERFORMANCE.csv']},seeds=seed,priors=len(priors),exposed=sum(int(r['connector_seen']) for r in rows),blacklist=digest(A/'checks/C0_blacklist.csv'))
 out.append(item)
 m=readj(M/'PROTOCOL.json')
 base='M2_OPEN_BASE';w='M2_OPEN_W1_UNCOND';sp='M2_OPEN_W1_SPARSE';zero='M2_OPEN_ZERO_UNCOND'
 arms=[base]+([zero] if p==A else [])+[w,sp]
 grids={a:m['grids']['M2_MAIN' if a==base else 'M2_W1'] for a in arms}
 for a,g in grids.items():
  for k in ['time','dt','noise','refresh','start','terminal']:
   assert g[k]==d['grids']['OLD18_TREE' if a==base else ('OLD18_TREE_OPEN_UNCOND' if p==A else 'OLD18_TREE_RW_UNCOND')][k],(a,k)
 proto={k:m[k] for k in ['scale','calibration','allocation','basis','caps','geometry','force','precision','bootstrap']}
 proto.update(arms=arms,grids=grids,repulsion=[w,sp],sources={a:base for a in arms[1:]},seeds=seed,priors=priors,old_protocol=digest(p/'PROTOCOL.json'),archive={},test=d['test'],singles=d.get('singles',[]),mirror_sha=digest(M/'PROTOCOL.json'),assets=item,trigger='eligible and not success; adopt successful or strictly greater minimum nonbond distance; independent sparse run for deployment, dense-derived TRIG reported separately',bank=readj(root/'checks/bank.json'),training=False)
 dump(q/'PROTOCOL.json',proto)
dump(root/'checks/history.json',out)
