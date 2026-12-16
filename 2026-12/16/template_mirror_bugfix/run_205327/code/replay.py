"""Independent CPU scoring, following the archived rules. No model execution."""
from probe import *
from collections import defaultdict
X=Path(os.environ['ARCHIVE'])
C=O/'checks'
binary='connected physical success collision_ok ok_nonbond ok_overlap ok_protein ok_target ok_direction region_ok absolute valid geometry all_atoms'.split()
counts='pocket_clashes bad_length bad_direction nonbond_clashes hard_overlaps'.split()
def keys(s,sel):return sorted(tuple(sorted(s.atoms[e].tolist())) for e in sel)
def events(s,x,sel,r):
 a,b=s.ii,s.jj
 hop=Chem.GetDistanceMatrix(assess.compose(s,sel,x),useBO=False,force=True)
 h=torch.tensor(hop[a.numpy(),b.numpy()])
 assert (h==1).sum()==len(sel)
 close=(norm(x[a]-x[b])<1.6)&(h>1)
 assert int(close.sum())==int(r['nonbond_clashes'])
 z={(int(i),int(j)):int(v) for i,j,v in zip(a[close],b[close],h[close])}
 return dict(hop2=sum(v==2 for v in z.values()),hop3=sum(v==3 for v in z.values()),hop4plus=sum(v>=4 for v in z.values()),contacts=json.dumps([[i,j,v] for (i,j),v in z.items()]),atom_pairs=json.dumps(keys(s,sel)))
def evaluate(s,r,v):
 if v is None:
  assert not r['complete'] and not r['physical'] and not r['success']
  for k in counts+['pred_MAE','min_nonbond_A']:r[k]=None
  r.update(hop2=None,hop3=None,hop4plus=None,contacts=None,atom_pairs=None)
 else:
  ob=pose(s,v['T'],v['R'],17)
  assert torch.equal(ob.core_pos,v['core_A']) and hash_t(v['T'],v['R'])==r['terminal']
  raw=rawscore(s,SimpleNamespace(**v),v['output'],ob)
  for k,val in raw.items():
   assert val==r[k] or str(val)==str(r[k]),(s.i,r['seed'],r['arm'],k,val,r[k])
  r.update(events(s,v['core_A'],v['output'],r))
 for k in binary:r[k]=int(r.get(k,0))
 return r
def baseline():
 assert digest(X/'PER_TRAJECTORY_RESULTS.csv')==proto['basis']['baseline_csv']
 origins={REF:H,NEW:DEV,NRW:DEV,'P_W1_L':X,'R_W1_L':X,'R_W2_RW':X}
 hashes={z:{p:h for h,p in (x.split('  ',1) for x in (z/'SAMPLES.sha256').read_text().splitlines())} for z in set(origins.values())}
 samples={}
 out=[]
 hops={(int(r['id']),int(r['seed']),r['arm']):r for r in listed(X/'checks/hops_by_endpoint.csv')}
 for r in listed(X/'PER_TRAJECTORY_RESULTS.csv'):
  if r['report'] not in 'R_BASE R_W1 R_W2 P_ZERO_TRIG P_ZERO_UNCOND P_W1_TRIG P_W1_UNCOND P_BASE'.split():continue
  for k in binary+counts+['id','seed','parent','N','complete','logical_steps','logical_heads','refined','adopt','steps','heads']:
   if r[k]!='':r[k]=int(r[k])
  for k in ['pred_MAE','single_s','refine_s','end_to_end_s','min_nonbond_A']:
   r[k]=float(r[k]) if r.get(k) else None
  i,sd,arm=r['id'],r['seed'],r['selected']
  assert i in rows and sd in proto['seeds']
  s=sample(i);z=origins[arm];p=Path('samples')/arm/(pkey(i,sd)+'.pt')
  v=None
  if r['complete']:
   assert digest(z/p)==hashes[z][str(p)]
   v=saved(z/p);assert v['output']==assess.signature(json.loads(r['output']))
  evaluate(s,r,v)
  if v and (i,sd,r['report']) in hops:
   h=hops[i,sd,r['report']]
   for k in ('hop2','hop3','hop4plus'):assert r[k]==int(h[k])
  r['origin']='archived'
  out.append(r)
 assert len(out)==384*8
 dump(C/'baseline_replayed.json',out)
 print('archived',len(out),sum(z['complete'] for z in out))
def state(arm,i,sd,eq):
 rec,v=linked(arm,i,sd)
 s=sample(i);r=evaluate(s,rec['row'].copy(),v)
 assert int(rows[i]['parent'])==r['parent'] and r['N']==s.n
 if arm.startswith('M1'):
  assert len(rec['equal'])==r['heads']
  for k,h in rec['equal']:eq.append(dict(arm=arm,id=i,seed=sd,k=k,sha256_inputs_logits=h))
 tr=rec['steps'];sch=spec(arm)
 assert len(tr)==r['steps']
 if v:assert len(tr)==sch['terminal']-sch['start']
 prev=r['init']
 for step in tr:
  k=step['k']
  assert step['pre']==prev and step['reset_A']==0 and step['ortho_det_max']<.001 and step['local_error_A']<.002
  for a,b in [('t','time'),('dt','dt'),('noise','noise')]:assert step[a]==sch[b][k]
  assert step['native_frame']==rng(i,sd,k,'native_frame') and step['reverse']==rng(i,sd,k,'reverse')
  assert step['dT_bound_A']<=.2 and step['dR_bound_rad']<=.12
  assert step['alpha']==(gains()['alpha']['L'] if step['t']<=.35 and arm in proto['repulsion'] else 0.)
  if step['alpha']==0:assert step['rep_max']==0
  if arm in fixed and step['refresh']:assert edgehash(s,map(int,step['graph']))==r['locked_hash']
  prev=step['post']
 if v:
  assert prev==r['terminal']
  if arm in fixed:assert edgehash(s,v['output'])==r['locked_hash']
 r['origin']='new';r.update(verified_heads=len(rec['equal']),verified_steps=len(tr))
 return r
def panel(name):
 m=defaultdict(dict);eq=[]
 perf=list(map(json.loads,open(O/'logs/performance.jsonl')))
 for arm in arms:
  p=[r for r in perf if r['panel']==name and r['arm']==arm]
  if not p:continue
  select_bank(arm);activate(arm)
  rr=[state(arm,i,sd,eq) for i in proto[name] for sd in proto['seeds']]
  wall=sum(r['wall_s'] for r in p);den=sum(r['pack_share_s'] for r in rr)
  for r in rr:
   r['elapsed']=r['pack_share_s']*wall/den
   m[r['id'],r['seed']][arm]=r
  print('verified',arm,len(rr),sum(r['complete'] for r in rr))
 assert m
 dump(C/(name+'_replayed.json'),list(m.values()))
 export(C/(name+'_equal.csv'),eq)
if __name__=='__main__':
 guardfiles();c.archive=PREV;setup('cpu',False);activate('M1_MAIN')
 if sys.argv[1]=='baseline':baseline()
 else:panel(sys.argv[1])
