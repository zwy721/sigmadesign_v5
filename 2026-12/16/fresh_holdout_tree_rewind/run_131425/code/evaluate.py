"""Read only sealed trajectory shards. No CUDA, training targets or reference poses."""
from analysis_io import *
from infer import ORIG,TREE,RW,TRIG,prior,edgehash,domain,assign
from tree_decode import capacity
from collections import defaultdict
import networkx as nx
metrics='connected valid all_atoms geometry absolute collision_ok ok_nonbond ok_protein ok_overlap ok_target ok_direction region_ok physical success'.split()
names=proto['reports']
def dead(s,sel):
 # Exact test on fixed-edge components. Existing templates may all be reassigned.
 graph=nx.Graph();graph.add_nodes_from(range(s.n))
 ends=s.f[s.atoms].tolist()
 graph.add_edges_from(ends[e] for e in sel)
 comps=list(nx.connected_components(graph))
 feasible=set();capable=set();cross=set()
 z=[np.zeros(n) for n in s.count]
 own={f:i for i,cc in enumerate(comps) for f in cc}
 for e,(x,y) in enumerate(ends):
  i,j=own[x],own[y]
  if i==j:continue
  cross.update([i,j])
  if i in feasible and j in feasible:continue
  proposed=[*sel,e]
  if not capacity(s,proposed):continue
  capable.update([i,j])
  if assign(s,proposed,z)!=None:feasible.update([i,j])
 out=[]
 for i,cc in enumerate(comps):
  sizes=sorted(int((s.f==f).sum()) for f in cc)
  out.append(dict(component=i,fragments=sorted(cc),fragment_atoms=sizes,closed=int(i not in feasible),reason='open' if i in feasible else 'pattern' if i in capable else 'capacity' if i in cross else 'no_domain'))
 return out
def dist(r):
 v=r.get('min_nonbond_A')
 return float('inf') if v is None else v
def rescore(i,seed,s):
 T,R=prior(i,seed,False);initial=hash_t(T,R)
 data={};states={};deadrows=[]
 for a in arms:
  activate(a)
  p=loc(a,i,seed);rec=readj(p);r=rec['row'];g=spec(a)
  assert rec['protocol']==version and (r['id'],r['seed'],r['arm'])==(i,seed,a)
  assert len(rec['steps'])==r['steps']
  u=r['init']
  if a!=RW:assert u==initial
  elif data[TREE]['eligible']:assert u==data[TREE]['terminal'] and r['start_jump_A']==0
  else:assert not r['complete'] and not r['steps']
  for j,st in enumerate(rec['steps']):
   k=g['start']+j
   assert st['pre']==u and st['k']==k and st['reset_A']==0
   assert (st['t'],st['dt'],st['noise'])==(g['time'][k],g['dt'][k],g['noise'][k])
   assert all(st[key]==rng(i,seed,k,key) for key in ['native_frame','reverse'])
   assert st['ortho_det_max']<1e-3
   u=st['post']
  if r['complete']:
   v=saved(p.with_suffix('.pt'));sel=v['output'];states[a]=v
   assert v['protocol']==version and u==r['terminal']==hash_t(v['T'],v['R'])
   assert sel==assess.signature(json.loads(r['output'])) and r['output_hash']==graph_id(sel)
   ob=pose(s,v['T'],v['R'],17)
   assert torch.equal(ob.core_pos,v['core_A']) and hash_t(ob.core_pos)==r['core_sha']
   check(s,sel,a==ORIG)
   q=rawscore(s,SimpleNamespace(**v),sel,ob)
   for key,x in q.items():assert r[key]==x,(i,seed,a,key,x,r[key])
   if a==TREE and not r['connected']:deadrows=dead(s,sel)
   if a==RW:
    orig=states[TREE]['output']
    assert set(sel)==set(orig) and r['locked_checks']==9
    for d in rec['decisions'].values():assert d['hash']==edgehash(s,orig)==edgehash(s,assess.signature(d['graph']))
    old=rawscore(s,SimpleNamespace(**v),orig,ob)
    assert old['physical']==q['physical']
    r.update(changed_template=int(orig!=sel),com_total_A=float(norm((v['T']-states[TREE]['T'])*SCALE).sum()),**{'fixed_'+k:old[k] for k in metrics})
  for k in metrics:
   r['raw_'+k]=val(r,k)
  good=r['eligible']
  for k in metrics:r[k]=r['raw_'+k]*good
  r['connector_seen']=int(rows[i]['connector_seen'])
  data[a]=r
 b,d=data[TREE],data[RW]
 trigger=int(b['eligible'] and not b['success'])
 take=int(trigger and d['complete'] and (d['success'] or dist(d)>dist(b)))
 key=RW if take else TREE
 data[TRIG]=dict(data[key],arm=TRIG,trigger=trigger,adopt=take,selected=key,steps=b['steps']+trigger*d['steps'],heads=b['heads']+trigger*d['heads'],pack_share_s=b['pack_share_s']+trigger*d['pack_share_s'])
 if key in states:states[TRIG]=states[key]
 return data,states,deadrows
def calc(rows_by,deadrows):
 summary=[];pairs=[];tr=[];mech=[];drift=[];severe=[]
 n=len(rows_by);assert n==768
 for scope in proto['strata']+['ORIG_cycle','ORIG_acyclic','TREE_eligible']:
  def keep(v):
   o=v[ORIG]
   return scope=='all' or o['stratum']==scope or scope==('C0_hit' if o['connector_seen'] else 'C0_miss') or (o['complete'] and scope==('ORIG_cycle' if o['cycles'] else 'ORIG_acyclic')) or (scope=='TREE_eligible' and v[TREE]['eligible'])
  pack=[v for v in rows_by if keep(v)]
  for a in names:
   rr=[v[a] for v in pack]
   summary.append(dict(scope=scope,arm=a,n=len(rr),parents=len({r['parent'] for r in rr}),**{k:sum(val(r,k) for r in rr) if rr else None for k in metrics+['complete','eligible','warnings','steps','heads','fallbacks','trigger','adopt']+['raw_'+m for m in metrics]}))
  for a,b in proto['comparisons']:
   comp=a+' - '+b
   if not pack:
    pairs.extend(dict(scope=scope,comparison=comp,metric=k,parents=0,n=0,status='NOT_ESTIMABLE') for k in metrics)
    continue
   pairs.extend(pair([v[a] for v in pack],[v[b] for v in pack],scope,comp,metrics+['raw_region_ok','raw_collision_ok']))
  if not pack:continue
  if scope in ['all','2-3','4-6','7+']:
   both=[v for v in pack if v[RW]['complete']]
   for a in [RW,TRIG]:
    ok=[v for v in both if a==RW or v[TRIG]['trigger']]
    for tag,sub in [('attempted',ok),('selected',both)]:
     if not sub:continue
     use=RW if tag=='attempted' else a
     radii=[v[use]['max_radius_A']-v[TREE]['max_radius_A'] for v in sub]
     com=[v[use].get('com_total_A',0) for v in sub]
     drift.append(dict(scope=scope,arm=a,readout=tag,n=len(sub),radius_median=float(np.median(radii)),radius_p95=float(np.percentile(radii,95)),com_total_median=float(np.median(com)),com_total_p95=float(np.percentile(com,95)),region_gain=sum(v[use]['region_ok']>v[TREE]['region_ok'] for v in sub),region_loss=sum(v[use]['region_ok']<v[TREE]['region_ok'] for v in sub)))
    for lo,hi in [(0,.8),(.8,1.1),(1.1,1.45),(1.45,1.6)]:
     sub=[v for v in pack if v[TREE]['eligible'] and lo<=dist(v[TREE])<hi]
     delta=[dist(v[a])-dist(v[TREE]) for v in sub if v[a]['complete']]
     h=sum(v[a]['ok_nonbond'] for v in sub)
     severe.append(dict(scope=scope,arm=a,low_A=lo,high_A=hi,n=len(sub),resolved=h,resolved_pct=h*100/len(sub) if sub else None,median_delta_A=np.median(delta) if delta else None,physical=sum(v[a]['physical'] for v in sub),success=sum(v[a]['success'] for v in sub)))
   for tag,sub in [('all',both),('changed',[v for v in both if v[RW]['changed_template']]),('same',[v for v in both if not v[RW]['changed_template']])]:
    for k in ['ok_direction','ok_target','physical','success']:
     x=[v[TREE][k] for v in sub];y=[v[RW]['fixed_'+k] for v in sub];z=[v[RW][k] for v in sub]
     mech.append(dict(scope=scope,assignment=tag,n=len(sub),metric=k,before=sum(x),pose_old_template=sum(y),after=sum(z),pose_net=sum(y)-sum(x),readout_net=sum(z)-sum(y)))
 for v in rows_by:
  o,b,d,t=[v[a] for a in names]
  tr.append(dict(id=o['id'],parent=o['parent'],seed=o['seed'],N=o['N'],cycles=o.get('cycles'),trigger=t['trigger'],adopt=t['adopt'],closed=b['closed'],changed=d.get('changed_template'),pose_old_template=d.get('fixed_success'),**{a+'_'+k:v[a][k] for a in names for k in ['connected','physical','success','ok_nonbond']}))
 for f,rs in [('SUMMARY',summary),('PAIRED',pairs),('MECHANISM',mech),('TRANSITIONS',tr),('checks/clash_severity_transitions',severe),('checks/radial_drift',drift),('checks/components',deadrows)]:
  export(O/(f+'.csv'),rs)
 times=list(map(json.loads,open(O/'logs/performance.jsonl')))
 perf=[]
 for a in names:
  rr=[v[a] for v in rows_by];wall=lambda name:sum(v['wall_s'] for v in times if v['arm']==name)
  frac=sum(v[TRIG]['trigger']*v[RW]['pack_share_s'] for v in rows_by)/sum(v[RW]['pack_share_s'] for v in rows_by)
  perf.append(dict(arm=a,measured_wall_s=wall(a) if a!=TRIG else None,estimated_total_s=wall(a)+(wall(TREE) if a==RW else 0) if a!=TRIG else wall(TREE)+wall(RW)*frac,logical_steps=sum(r['steps'] for r in rr),heads=sum(r['heads'] for r in rr),incremental_steps=sum(v[TRIG]['trigger']*v[RW]['steps'] for v in rows_by) if a==TRIG else None,pack_share_worker_s=sum(r['pack_share_s'] for r in rr)))
 export(O/'PERFORMANCE.csv',perf)
def main():
 guardfiles()
 assert readj(O/'checks/stage1_complete.json')['protocol']==version
 c.archive=O;setup('cpu',False);activate(ORIG)
 counts=Counter();graphs={};smiles=[];edges=[];deadrows=[];allrows=[]
 progress('CPU_RESCORE')
 dest=O/'structures'
 with ExitStack() as stack:
  f={a:stack.enter_context(open(dest/(a+'.sdf'),'w')) for a in names}
  gz=stack.enter_context(gzip.open(dest/'GRAPHS.jsonl.gz','wt'))
  for i in proto['test']:
   s=sample(i)
   ff=O/'frames'/f'{i}.pt';assert digest(ff)==rows[i]['frame_sha']
   m=saved(ff);frame=(None,m['origin'].double(),m['axes'].double())
   for sd in proto['seeds']:
    data,states,ds=rescore(i,sd,s)
    data[TREE]['closed']=int(any(y['closed'] for y in ds))
    deadrows.extend(dict(id=i,seed=sd,N=s.n,**y) for y in ds)
    allrows.append(data)
    for a,r in data.items():
     name=f'{a}_{i}_{sd}';entry=dict(name=name,id=i,seed=sd,arm=a,status=r['status'],success=r['success'],physical=r['physical'])
     sm=dict(**entry,record='',smiles='',export=r['status'])
     if a in states:
      v=states[a];sel=v['output']
      block,smi,status,world=molecule(s,r,v['core_A'],sel,frame,name)
      f[a].write(block);counts[a]+=1
      sm.update(record=counts[a],smiles=smi,export=status)
      ee=graph_details(s,sel,pose(s,v['T'],v['R'],17))
      edges.extend(dict(**entry,**e) for e in ee)
      graphs[name]=dict(**entry,edges=ee,world_A=world,keys=s.keys,atom_fragment=s.f.tolist(),output=sel)
      print(json.dumps(graphs[name],default=lambda z:z.item(),allow_nan=False),file=gz)
     smiles.append(sm)
   if len(allrows)%96==0:progress('CPU_RESCORE',pairs=len(allrows))
 export(O/'structures/SMILES.csv',smiles);export(O/'structures/CONNECTIONS.csv',edges)
 export(O/'PER_TRAJECTORY_RESULTS.csv',[v[a] for v in allrows for a in names])
 calc(allrows,deadrows)
 err=0.;readback=set()
 for a in names:
  for mol in Chem.SDMolSupplier(str(dest/(a+'.sdf')),sanitize=False,removeHs=False,strictParsing=True):
   name=mol.GetProp('_Name');assert name not in readback;readback.add(name)
   g=graphs[name]
   assert g['arm']==a and mol.GetNumAtoms()==len(g['world_A'])
   err=max(err,float(np.linalg.norm(mol.GetConformer().GetPositions()-g['world_A'],axis=1).max()))
   assert all(mol.GetBondBetweenAtoms(e['atom_a'],e['atom_b']) is not None for e in g['edges'])
 assert readback==set(graphs) and err<1e-4
 dump(O/'checks/verification.json',dict(ok=True,records=counts,total_readback=len(graphs),max_atom_error_A=err,independent_rawscore_mismatches=0,trajectories=768*3,policies=768,stop=False,lock=digest(O/'TEST_LOCK.json')))
 progress('VERIFIED',records=counts)
 note(f'CPU 重算完成。全部 {len(graphs)} 条 SDF 独立回读，最大原子误差 {err:.8f} Å。')
if __name__=='__main__':main()
