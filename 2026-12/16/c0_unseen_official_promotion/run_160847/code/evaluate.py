"""Read only sealed trajectory shards. No CUDA, training targets or reference poses."""
from analysis_io import *
from infer import ORIG,TREE,RW,TRIG,OPEN,OW,OT,prior,edgehash,domain,assign,origins,fixed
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
  if a not in fixed:assert u==initial
  elif data[origins[a]]['eligible']:assert u==data[origins[a]]['terminal'] and r['start_jump_A']==0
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
   if a in (TREE,OPEN) and not r['connected']:deadrows.extend(dict(x,arm=a,id=i,seed=seed,parent=r['parent'],N=s.n) for x in dead(s,sel))
   if a in fixed:
    orig=states[origins[a]]['output']
    assert set(sel)==set(orig) and r['locked_checks']==9
    for d in rec['decisions'].values():assert d['hash']==edgehash(s,orig)==edgehash(s,assess.signature(d['graph']))
    old=rawscore(s,SimpleNamespace(**v),orig,ob)
    assert old['physical']==q['physical']
    r.update(changed_template=int(orig!=sel),com_total_A=float(norm((v['T']-states[origins[a]]['T'])*SCALE).sum()),**{'fixed_'+k:old[k] for k in metrics})
  for k in metrics:
   r['raw_'+k]=val(r,k)
  good=r['eligible']
  for k in metrics:r[k]=r['raw_'+k]*good
  r['connector_seen']=int(rows[i]['connector_seen'])
  data[a]=r
  r.update({k:int(rows[i][k]) for k in proto['scopes']})
  r['closed']=int(any(x['closed'] for x in deadrows if x['arm']==a)) if a in (TREE,OPEN) else ''
  r['total_steps']=r['steps']+(data[origins[a]]['steps'] if a in fixed else 0)
  r['total_heads']=r['heads']+(data[origins[a]]['heads'] if a in fixed else 0)
 for base,suffix,deploy in families:
  b,d=data[base],data[suffix]
  trigger=int(b['eligible'] and not b['success'])
  take=int(trigger and d['complete'] and (d['success'] or dist(d)>dist(b)))
  key=suffix if take else base
  data[deploy]=dict(data[key],arm=deploy,trigger=trigger,adopt=take,selected=key,total_steps=b['steps']+trigger*d['steps'],total_heads=b['heads']+trigger*d['heads'],pack_share_s=b['pack_share_s']+trigger*d['pack_share_s'])
  if key in states:states[deploy]=states[key]
 return data,states,deadrows
families=[(TREE,RW,TRIG),(OPEN,OW,OT)]
strict,parent,allmulti,seen_scope=proto['scopes']
def calc(rows_by,deadrows):
 summary=[];pairs=[];tr=[];mech=[];drift=[];severe=[]
 packs={'singleton':[v for v in rows_by if v[ORIG]['N']==1]}
 for group in proto['scopes']:
  pack=[v for v in rows_by if v[ORIG][group]]
  packs[group]=pack
  for n in proto['strata']:packs[group+'/N'+n]=[v for v in pack if v[ORIG]['stratum']==n]
  for sd in proto['seeds']:packs[group+'/'+str(sd)]=[v for v in pack if v[ORIG]['seed']==sd]
  for cy in [True,False]:packs[group+('/cycle' if cy else '/acyclic')]=[v for v in pack if v[ORIG]['complete'] and bool(v[ORIG]['cycles'])==cy]
 for scope,pack in packs.items():
  for a in names:
   rr=[v[a] for v in pack]
   summary.append(dict(scope=scope,arm=a,n=len(rr),parents=len({r['parent'] for r in rr}),closed=sum(r['closed']==1 for r in rr),cyclic=sum(r.get('cycles',0)>0 for r in rr),**{k:sum(val(r,k) for r in rr) if rr else None for k in metrics+['complete','eligible','warnings','total_steps','total_heads','fallbacks','trigger','adopt']+['raw_'+m for m in metrics]}))
  for a,b in proto['comparisons']:
   comp=a+' - '+b
   if not pack:
    pairs.extend(dict(scope=scope,comparison=comp,metric=k,parents=0,n=0,status='NOT_ESTIMABLE') for k in metrics)
    continue
   pairs.extend(pair([v[a] for v in pack],[v[b] for v in pack],scope,comp,metrics+['raw_region_ok','raw_collision_ok']))
  if not pack:continue
  for TREE,RW,TRIG in families:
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
     mech.append(dict(scope=scope,arm=RW,assignment=tag,n=len(sub),metric=k,before=sum(x),pose_old_template=sum(y),after=sum(z),pose_net=sum(y)-sum(x),readout_net=sum(z)-sum(y)))
 for v in rows_by:
  o=v[ORIG]
  tr.append(dict(id=o['id'],parent=o['parent'],seed=o['seed'],N=o['N'],cycles=o.get('cycles'),**{a+'_'+k:v[a].get(k) for a in names for k in ['connected','physical','success','ok_nonbond','closed','changed_template','fixed_success','trigger','adopt']}))
 for f,rs in [('SUMMARY',summary),('PAIRED',pairs),('MECHANISM',mech),('TRANSITIONS',tr),('checks/clash_severity_transitions',severe),('checks/radial_drift',drift),('checks/closed_components',deadrows)]:
  export(O/(f+'.csv'),rs)
 times=list(map(json.loads,open(O/'logs/performance.jsonl')))
 perf=[];cost={}
 for panel in ('test','singles'):
  sub=packs[allmulti if panel=='test' else 'singleton']
  wall=lambda a:sum(v['wall_s'] for v in times if v['arm']==a and v['panel']==panel)
  for a in names:
   rr=[v[a] for v in sub];estimate=wall(a);frac=None
   for b,u,t in families:
    if a==u:estimate+=wall(b)
    if a==t:
     den=sum(v[u]['pack_share_s'] for v in sub)
     frac=sum(v[t]['trigger']*v[u]['pack_share_s'] for v in sub)/den if den else 0.
     estimate=wall(b)+wall(u)*frac
   perf.append(dict(panel=panel,arm=a,measured_wall_s=wall(a) if a in arms else None,estimated_total_s=estimate,ratio=estimate/wall(ORIG),trigger_fraction_worker_time=frac,logical_steps=sum(r['total_steps'] for r in rr),heads=sum(r['total_heads'] for r in rr),trigger=sum(r.get('trigger',0) for r in rr),worker_s=sum(r['pack_share_s'] for r in rr)))
   if panel=='test':cost[a]=estimate/wall(ORIG)
 export(O/'PERFORMANCE.csv',perf)
 lookup={(r['scope'],r['comparison'],r['metric']):r for r in pairs}
 votes={};rank={}
 for base,u,t in families:
  gates={'time':cost[t]<=1.15,'safe':not (O/'STOP.json').exists()}
  for a in (u,t):
   comp=a+' - '+ORIG
   for k in ['success','physical']:
    gates[a+k+'_strict']=lookup[strict,comp,k]['net']>0
    gates[a+k+'_all']=lookup[allmulti,comp,k]['lo95']>0
    gates[a+k+'_seeds']=all(lookup[allmulti+'/'+str(sd),comp,k]['net']>0 for sd in proto['seeds'])
   gates[a+'_region']=all(lookup[g,comp,'raw_region_ok']['hi95']>=0 for g in [strict,allmulti])
  votes[t]=dict(passed=all(gates.values()),checks=gates,ratio=cost[t])
  if all(gates.values()):rank[t]=[lookup[g,t+' - '+ORIG,k]['left'] for g in [strict,allmulti] for k in ['success','physical']]+[int(t==OT)]
 winner=max(rank,key=rank.get) if rank else None
 dump(O/'checks/promotion.json',dict(winner=winner,votes=votes))
 note('锁定门槛自动判定 '+str(winner)+'，分项详见 checks/promotion.json。')
root=O/'structures'
def topo(m):
 return ([(a.GetAtomicNum(),a.GetFormalCharge(),a.GetTotalNumHs(),a.GetIsAromatic()) for a in m.GetAtoms()],sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()) for b in m.GetBonds()))
def main():
 guardfiles();c.archive=O;setup('cpu',False);activate(ORIG)
 assert readj(O/'checks/stage1_complete.json')['protocol']==version
 progress('CPU_RESCORE')
 expected={};counts=Counter();smiles=[];edges=[];results=[];deadrows=[];priors=[]
 with ExitStack() as stack:
  files={a:stack.enter_context(open(root/(a+'.sdf'),'w')) for a in names}
  gs=stack.enter_context(gzip.open(root/'GRAPHS.jsonl.gz','wt'))
  for i in proto['test']+proto['singles']:
   s=sample(i)
   for sd in proto['seeds']:
    batch,state,deadlist=rescore(i,sd,s)
    deadrows+=deadlist
    priors.append(dict(id=i,seed=sd,sha256=digest(O/'prior'/(pkey(i,sd)+'.pt'))))
    obs={a:pose(s,v['T'],v['R'],17) for a,v in state.items()}
    frame=O/'frames'/f'{i}.pt';assert digest(frame)==rows[i]['frame_sha']
    f=saved(frame);origin,axes=f['origin'].double(),f['axes'].double()
    assert (axes.T@axes-torch.eye(3)).abs().max()<1e-6 and torch.linalg.det(axes)>.999999
    for a in names:
     r=batch[a];x=state.get(a);name=f'{a}_{i}_{sd}'
     r.setdefault('total_steps',r['steps']);r.setdefault('total_heads',r['heads'])
     entry=dict(name=name,arm=a,id=i,parent=r['parent'],seed=sd,N=s.n,status=r['status'],success=r['success'],physical=r['physical'])
     for k in metrics:r[k]=val(r,k)
     sm=dict(**entry,record='',smiles='')
     if x:
      ob=obs[a];sel=x['output'];world=ob.core_pos.double()@axes.T+origin
      assert torch.allclose((world-origin)@axes,ob.core_pos.double(),atol=1e-7,rtol=1e-7)
      mol=assess.compose(s,sel,world)
      assert str(Chem.SanitizeMol(mol,catchErrors=True))==r['sanitize']=='SANITIZE_NONE'
      mol.SetProp('_Name',name);mol.GetConformer().Set3D(True)
      sf=files[a];sf.write(Chem.MolToMolBlock(mol,kekulize=True))
      smi=Chem.MolToSmiles(mol)
      for k in ['id','parent','seed','N','arm','connected','status','success','physical','output','output_hash']:
       sf.write(f'>  <{k}>\n{r[k]}\n\n')
      sf.write(f'>  <SMILES>\n{smi}\n\n>  <FRAME>\nprotein world angstrom\n\n$$$$\n')
      counts[a]+=1;sm.update(record=counts[a],smiles=smi)
      expected[name]=(topo(mol),world.numpy())
      ee=graph_details(s,sel,ob);edges.extend(dict(**entry,**e) for e in ee)
      print(json.dumps(dict(**entry,world_A=world.tolist(),atom_fragment=s.f.tolist(),body_keys=s.keys,edges=ee),default=lambda z:z.item()),file=gs)
     smiles.append(sm)
    results.append(batch)
    if len(results)%96==0:progress('CPU_EXPORT',pairs=len(results))
 assert len(results)==231
 export(O/'PER_TRAJECTORY_RESULTS.csv',[v[a] for v in results for a in names])
 export(root/'CONNECTIONS.csv',edges);export(root/'SMILES.csv',smiles);export(O/'checks/prior.csv',priors)
 seen=set();err=0.
 for a in names:
  for mol in Chem.SDMolSupplier(str(root/(a+'.sdf')),sanitize=True,removeHs=False,strictParsing=True):
   name=mol.GetProp('_Name');top,xyz=expected[name]
   assert name not in seen and topo(mol)==top
   seen.add(name)
   err=max(err,float(np.linalg.norm(mol.GetConformer().GetPositions()-xyz,axis=1).max()))
 assert err<.0001 and seen==set(expected)
 dump(O/'checks/verification.json',dict(ok=True,rescored=sum(v[a]["complete"] for v in results for a in arms),rescore_mismatches=0,protocol=version,records=counts,sanitized=len(seen),max_atom_error_A=err,topology_mismatches=0,prior_pairs=len(results)))
 calc(results,deadrows)
 progress('COMPLETE',sanitized=len(seen),max_error_A=err)
if __name__=='__main__':main()
