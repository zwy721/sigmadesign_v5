from common_io import *
X=Path(os.environ['ARCHIVE'])
s=(X/'code/probe.py').read_text()
s=s.replace('fixed=set(arms)-{"P_W2_MAIN"}','''fixed=set(arms)-{"M1_MAIN","M2_MAIN"}
def select_bank(arm):
 import tree_decode
 if not hasattr(c,'banks'):
  c.banks=[c.layouts,c.Layouts(saved(O/'bodies_clean.pt'))]
  c.blocked=readj(O/'mask.json')
 which=int('M2' in arm)
 if c.layouts is not c.banks[which]:c.sample.cache_clear()
 c.layouts=c.banks[which]
 tree_decode.blocked=None if which else c.blocked
def verified_heads(tasks,k):
 # Compare unmodified and masked domains on the SAME observations and encoder activations.
 obs=[pose(sample(t.i),t.T,t.R,k) for t in tasks]
 features=connector_features(obs,[rng(t.i,t.seed,k,'connection_frame') for t in tasks],k)
 values=[]
 for t,ob,(_,h) in zip(tasks,obs,features):
  s=sample(t.i)
  import tree_decode as td
  td.domain(s)
  assert s.l is ob.layout
  captured=[]
  hook=c.dec.bond_head.register_forward_hook(lambda m,args,y:captured.append((args[0].detach().clone(),y.detach().clone())))
  try:
   orig=SimpleNamespace(**vars(s));del orig.treeproblem
   mask=td.blocked;td.blocked=None
   try:td.domain(orig);first=heads(orig,ob,h)
   finally:td.blocked=mask
   second=heads(s,ob,h)
  finally:hook.remove()
  assert len(captured)==4
  for (i,u),(j,v) in zip(captured[:2],captured[2:]):
   assert hash_t(i,u)==hash_t(j,v)
  assert np.array_equal(first[0],second[0])
  assert all(np.array_equal(a,b) for a,b in zip(first[1],second[1],strict=True))
  t.equal.append([k,hash_t(*(x for pair in captured[:2] for x in pair))])
  values.append(second)
 return values
''')
s=s.replace("a=arm[0]+'_W2_MAIN' if arm.endswith('_RW') else REF if arm[0]=='R' else NEW","a=proto['sources'][arm]").replace("t.model='C0'","t.equal=[];t.model='C0'").replace("0. if arm=='R_ZERO' else cfg['alpha'][arm[-1] if '_W1_' in arm else 'L']","cfg['alpha']['L'] if arm in proto['repulsion'] else 0.").replace("elif arm=='R_W2_MAIN':","elif arm in ('R_M2_MAIN','R_M2_W2_MAIN'):").replace(' activate(arm);sch=', ' select_bank(arm);activate(arm);sch=').replace('values=predict(active,k);','values=verified_heads(active,k) if arm.startswith("M1") else predict(active,k);').replace('result=dict(audit=t.audit','result=dict(equal=t.equal,audit=t.audit')
(O/'code/probe.py').write_text(s)
s=(X/'code/tree_decode.py').read_text().replace('def domain(s):','blocked=None\ndef domain(s):').replace(' sites={i:',''' if blocked is not None:
  pats={i:[p.difference(blocked[b['key']]) for p in pats[i]] for i,b in enumerate(s.l.bodies)}
 sites={i:''').replace(' occupancy(p,sel);options(s,sel)',''' occupancy(p,sel);options(s,sel)
 if blocked is not None:
  for e,v in sel.items():
   for (f,_),j in zip(p.ends[e],p.options[e][v]):
    assert j not in blocked[s.keys[f]]''')
(O/'code/tree_decode.py').write_text(s)
s=(X/'code/runner.py').read_text()
s=s[:s.index('def choose_stage')]+s[s.index('def sweep'):]
s=s.replace("arms if panel=='first32' else choose_stage()","arms").replace("checks/cpu.json","checks/unit_tests.json").replace("check['protocol']==version","check['protocol']==proto['basis']['baseline_protocol']")
s=s.replace(" for f,sha256 in readj(O/'ENVIRONMENT.json')['source_sha256'].items():assert digest(f)==sha256,f"," for line in (O/'checks/main.sha256').read_text().splitlines():\n  h,p=line.split('  ',1);assert digest(p)==h")
(O/'code/runner.py').write_text(s)
