"""Independent post-run verification. Do not change the frozen inference, scores or structures."""
import csv,json,sys,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from rdkit import Chem
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(name):
 return list(csv.DictReader(open(R/name)))
def save(name,rs):
 with open(R/name,'w') as f:
  w=csv.DictWriter(f,list(rs[0]));w.writeheader();w.writerows(rs)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
lock=json.load(open(R/'TEST_LOCK.json'))
assert sha(R/'TEST_LOCK.json')==json.load(open(R/'OPENED.json'))['test_lock']
for k,h in lock['files'].items():assert sha(R/k)==h,k
assert not (R/'STOP.json').exists()
protocol=json.load(open(R/'PROTOCOL.json'))
ar=protocol['reports']
A,B,C,D=ar
q=read('PER_TRAJECTORY_RESULTS.csv')
key=lambda r:(r['id'],r['seed'])
scores={(r['arm'],*key(r)):r for r in q}
assert len(q)==len(scores)==3072
sm=read('structures/SMILES.csv')
molstatus={};fix=[]
for a in ar:
 for m in Chem.SDMolSupplier(str(R/'structures'/(a+'.sdf')),sanitize=False,removeHs=False,strictParsing=True):
  result=str(Chem.SanitizeMol(m,catchErrors=True))
  molstatus[m.GetProp('_Name')]=result
assert len(molstatus)==2994
for r in sm:
 s=scores[r['arm'],*key(r)]
 if not r['record']:assert s['status']=='source_disconnected';continue
 assert r['smiles'] and molstatus[r['name']]==s['sanitize']=='SANITIZE_NONE'
 if r['export']=='raw_unsanitized':
  assert s['connected']=='0' and s['raw_valid']=='1'
  r['export']='sanitized';fix.append(r['name'])
if fix:
 assert len(fix)==336
 save('structures/SMILES.csv',sm)
for t in read('TRANSITIONS.csv'):
 a,b,c,d=[scores[z,*key(t)] for z in ar]
 assert a['init']==b['init']
 no=int(b['eligible'])==0
 assert no==(c['status']=='source_disconnected')
 if not no:assert c['init']==b['terminal'] and float(c['start_jump_A'])==0 and c['locked_checks']=='9'
 do=not no and b['success']=='0'
 def dist(r):return float(r['min_nonbond_A'] or 'inf')
 use=do and (c['success']=='1' or dist(c)>dist(b))
 assert do==int(d['trigger']) and use==int(d['adopt'])
 assert d['terminal']==(c if use else b)['terminal']
 assert d['steps']==str(int(b['steps'])+int(do)*int(c['steps']))
ids=sorted(set(int(r['parent']) for r in q))
assert len(ids)==256
pairs=read('PAIRED.csv');tested=0
for scope in protocol['strata']:
 chosen=sorted(set(int(r['parent']) for r in q if scope in ('all','C0_hit',r['stratum'])))
 if not chosen:
  assert scope=='C0_miss'
  continue
 draws=np.random.default_rng(81271).integers(0,len(chosen),size=(10000,len(chosen)))
 for l,h in protocol['comparisons']:
  for k in ['physical','success']:
   ss=defaultdict(int)
   for r in q:
    if r['arm'] in [l,h]:ss[int(r['parent'])]+=(1 if r['arm']==l else -1)*int(r[k])
   effect=np.array([ss[p] for p in chosen])
   ci=np.quantile(effect[draws].mean(1)*100/3,[.025,.975])
   v,=[j for j in pairs if j['comparison']==l+' - '+h and j['scope']==scope and j['metric']==k]
   assert np.allclose(ci,list(map(float,[v['lo95'],v['hi95']]))) and abs(float(v['pp'])-effect.mean()*100/3)<1e-8
   tested+=1
comp=defaultdict(list)
for v in read('checks/components.csv'):comp[key(v)].append(v)
table=[]
for (i,sd),cs in comp.items():
 sizes=sorted(len(json.loads(r['fragments'])) for r in cs)
 table.append(dict(id=i,seed=sd,N=cs[0]['N'],sizes=str(tuple(sizes)),closed=int(any(int(v['closed']) for v in cs)),all_blocked=int(all(int(v['closed']) for v in cs)),capacity=int(any(v['reason']=='capacity' for v in cs)),patterns=int(any(v['reason']=='pattern' for v in cs))))
save('checks/closed_components.csv',table)
print(Counter((z['capacity'],z['patterns'],z['all_blocked']) for z in table))
for dims in ('(2, 2)','(2, 3)'):print(dims,Counter(z['closed'] for z in table if z['sizes']==dims))
summary={}
for a in ar[:3]:
 steps=[]
 for r in q:
  if r['arm']!=a:continue
  steps.extend(json.load(open(R/'samples'/a/(r['id']+'_'+r['seed']+'.json')))['steps'])
 summary[a]=dict(steps=len(steps),max_atom_step_A=max(v['atom_step_A'] for v in steps),max_rotation_error=max(v['ortho_det_max'] for v in steps),warnings=dict(Counter(w for v in steps for w in v['warnings'])),max_refresh_jump=max(v['reset_A'] for v in steps))
print(summary)
json.dump(dict(protocol_unchanged=True,paired_ci_checks=tested,chemical_checks=dict(Counter(molstatus.values())),export_status='sanitize read back separately from masked connected score',disconnected_sanitized=sum(v['connected']=='0' and v['raw_valid']=='1' for v in q),motion=summary),open(R/'checks/additional_verification.json','w'),indent=2)
