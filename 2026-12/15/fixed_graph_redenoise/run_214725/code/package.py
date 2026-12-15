"""Archive results without checkpoints, caches or intermediate network tensors."""
from common_io import *
import zipfile,gzip
assert readj(O/'checks/verification.json')['validation']=='PASS'
assert not (O/'STOP.json').exists()
files=[p for p in O.iterdir() if p.is_file() and p.suffix in ('.md','.sh','.csv','.yaml','.json')]
for name in ['code','official','structures','checks','logs']:
 files.extend(p for p in (O/name).glob('*') if p.is_file() and p.suffix in ('.json','.csv','.sdf','.py','.jsonl','.sh','.yaml','.gz','.log'))
for path in (O/'incidents').glob('*/'):
 files.extend(p for p in path.glob('*') if p.is_file() and p.suffix in ['.txt','.json','.log'])
files=sorted(set(files))
hashes=O/'DELIVERABLES.sha256'
hashes.write_text(''.join(f'{digest(p)}  {p.relative_to(O)}\n' for p in files))
files.append(hashes)
arc=O/'RESULTS_214725.zip'
with zipfile.ZipFile(arc,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for p in files:z.write(p,p.relative_to(O))
with zipfile.ZipFile(arc) as z:assert z.testzip() is None
print(arc.name,len(files),arc.stat().st_size,digest(arc))
