"""Standalone read-only verification of locked IDs, endpoints and clustered statistics."""
import csv,json,hashlib
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
def read(k): return json.loads((root/k).read_text())
def table(k):
 with (root/k).open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256((root/p).read_bytes()).hexdigest()
lock=read('TEST_LOCK.json')
assert read('OPENED.json')['test_lock']==sha('TEST_LOCK.json')
for k,h in lock['files'].items():assert sha(k)==h,k
before=read('checks/preopen_attempt_1/FROZEN.json')
assert [k for k,h in before.items() if sha(k)!=h]==['code/runner.py']
assert read('checks/engineering.json')['ok']
assert not (root/'STOP.json').exists()
p=read('PROTOCOL.json')
I={int(r['id']):r for r in table('test_manifest.csv')}
rows=table('PER_TRAJECTORY_RESULTS.csv')
records={(int(r['id']),int(r['seed']),r['arm']):r for r in rows}
assert len(rows)==len(records)==77*3*7
assert len(I)==100
for i in p['test']+p['singles']:
 for sd in p['seeds']:
  for a in p['reports']:
   r=records[i,sd,a]
   assert r['parent']==I[i]['parent']
   if not int(r['eligible']):assert r['physical']==r['success']=='0'
   if a.endswith('_TRIG'):
    base=a[:-5];b=records[i,sd,base];d=records[i,sd,base+'_UNCOND']
    trigger=b['eligible']=='1' and b['success']=='0'
    selected=trigger and d['complete']=='1' and (d['success']=='1' or float(d['min_nonbond_A'] or 'inf')>float(b['min_nonbond_A'] or 'inf'))
    assert int(r['trigger'])==trigger and int(r['adopt'])==selected
    assert r['output_hash']==(d if selected else b)['output_hash']
   if a.endswith('_UNCOND') and r['complete']=='1':
    b=records[i,sd,a[:-7]]
    assert r['init']==b['terminal'] and float(r['start_jump_A'])==0 and int(r['locked_checks'])==9
    assert json.loads(r['output']).keys()==json.loads(b['output']).keys()
    assert r['fixed_physical']==r['physical']
assert read('checks/verification.json')['ok']
pairs={(r['scope'],r['comparison'],r['metric']):r for r in table('PAIRED.csv')}
checked=0
for scope in p['scopes']:
 ids=[i for i in p['test'] if I[i][scope]=='1']
 parents=sorted({int(I[i]['parent']) for i in ids})
 clusters=[[(i,sd) for i in ids if int(I[i]['parent'])==g for sd in p['seeds']] for g in parents]
 assert all(len({I[i]['canonical'] for i,sd in cl})==1 for cl in clusters)
 assert len(parents)==len({I[i]['canonical'] for i in ids})
 samples=np.random.default_rng(81271).integers(len(parents),size=(10000,len(parents)))
 size=np.array(list(map(len,clusters)))[samples].sum(axis=1)
 for a,b in p['comparisons']:
  for k in ['success','physical']:
   r=pairs[scope,a+' - '+b,k]
   x=[[int(records[i,s,a][k])-int(records[i,s,b][k]) for i,s in cl] for cl in clusters]
   dif=np.array([sum(v) for v in x])
   ci=np.quantile(dif[samples].sum(axis=1)/size,[.025,.975])*100
   assert np.allclose(ci,[float(r['lo95']),float(r['hi95'])],rtol=0,atol=1e-10)
   assert int(r['net'])==dif.sum() and int(r['gain'])==sum(v.count(1) for v in x) and int(r['loss'])==sum(v.count(-1) for v in x)
   checked+=1
print(json.dumps(dict(ok=True,paired_checks=checked,rows=len(rows),test_lock=sha('TEST_LOCK.json'),preopening_change='runner.py only')))

