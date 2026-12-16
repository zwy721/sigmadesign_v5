from banklib import *
import shutil
ids,rows,seeds=dev()
proto=read(X/'PROTOCOL.json')
assert seeds==[14317,28109,46703]
for f,h in proto['archive'].items():assert sha(Path(f))==h
for base in (X,DEV,T):
 assert all(read(base/'PROTOCOL.json')[k]==proto[k] for k in ['first32','next96','seeds'])
for name in ['DELIVERABLES.sha256','SAMPLES.sha256']:
 for ln in (X/name).read_text().splitlines():
  h,f=ln.split('  ',1)
  assert sha(X/f)==h,f
for f,h in read(X/'ASSETS.json')['assets'].items():
 assert sha(Path(f))==h,f
export(O/'INPUT_MANIFEST.csv',[rows[i] for i in ids])
(O/'prior').mkdir(exist_ok=True)
for i in ids:
 for f,k in [('inputs','input_sha'),('labels','label_sha')]:assert sha(P/f/f'{i}.pt')==rows[i][k]
 for sd in seeds:
  v=f'{i}_{sd}.pt'
  assert sha(X/'prior'/v)==sha(DEV/'prior'/v)==proto['priors'][v]
  shutil.copyfile(X/'prior'/v,O/'prior'/v)
ref=Path('experiments/2026-12/15/fixed_graph_redenoise/run_214725/checks/reference_endpoints.json')
assert sha(ref)==proto['reference_sha']
write(C/'inputs.json',dict(dev=len(ids),seeds=seeds,prior_count=len(ids)*3,ref_sha=sha(ref),assets_sha=sha(X/'ASSETS.json'),baseline_protocol=sha(X/'PROTOCOL.json'),baseline_samples=sha(X/'SAMPLES.sha256'),baseline_csv=sha(X/'PER_TRAJECTORY_RESULTS.csv')))
print('input hash checks passed')
