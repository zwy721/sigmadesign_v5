"""CPU-only independent re-score, paired analyses and SD round-trip."""
from records import *
from collections import defaultdict
from openrun import edgehash
old=BASE+'_RW_UNCOND';new=NRW+'_UNCOND';ot=BASE+'_RW_TRIG';nt=NRW+'_TRIG'
names=[BASE,NEW,old,new,ot,nt]
contrasts=[(NEW,BASE),(new,old),(nt,ot)]
root=O/'structures'
def topo(m):
 return ([(a.GetAtomicNum(),a.GetFormalCharge(),a.GetTotalNumHs(),a.GetIsAromatic()) for a in m.GetAtoms()],sorted((min(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),max(b.GetBeginAtomIdx(),b.GetEndAtomIdx()),b.GetBondTypeAsDouble()) for b in m.GetBonds()))
def collect():
 guardfiles();c.archive=PREV;setup('cpu',False);activate(NEW)
 assert readj(O/'checks/stage1_complete.json')['protocol']==version
 for f,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/f)==h
 progress('CPU_EXPORT')
 results=[];smiles=[];edges=[];closed_rows=[];calls=[];motion=[];changes=[];expected={};counts=Counter()
 with ExitStack() as stack:
  files={a:stack.enter_context(open(root/(a+'.sdf'),'w')) for a in names}
  gs=stack.enter_context(gzip.open(root/'GRAPHS.jsonl.gz','wt'))
  for i,sd in tasks():
   s=sample(i);state={};obs={};batch={};flags={}
   prior_hash=hash_t(*prior(i,sd,False))
   for source,a in [(BASE,BASE),(NEW,NEW),(ORW,old),(NRW,new)]:
    obj,x=record(source,i,sd);v=obj['row'].copy();v['arm']=a
    state[a]=x;batch[a]=v
    if a==NEW:
     for item in obj['audit']:
      calls.append(dict(id=i,seed=sd,N=s.n,k=item['k'],decode_ms=item['ms'],banned=item['banned'],rejections=len(item['reject'])))
    if not x:
     assert not v['complete']
     continue
    if a in (NEW,BASE):
     assert v['init']==prior_hash
     flags[a]=closed(s,x['output'])
    else:
     src=BASE if a==old else NEW
     assert batch[src]['terminal']==v['init'] and set(x['output'])==set(state[src]['output'])
     assert v['start_jump_A']==0
    for j,step in enumerate(obj['steps']):
     k=j+(8 if a in (old,new) else 0)
     assert step['k']==k and step['reset_A']==0. and step['ortho_det_max']<.001
     assert step['t']==float(c.ts[k]) and step['dt']==float(c.ts[k]-c.ts[k+1]) and step['noise']==float(c.ns[k])
     assert all(step[st]==rng(i,sd,k,st) for st in ['native_frame','reverse'])
     assert step['pre']==(obj['steps'][j-1]['post'] if j else v['init'])
    if a in (new,old):
     assert all(edgehash(s,assess.signature(d['graph']))==edgehash(s,x['output']) for d in obj['decisions'].values())
    motion.append(dict(id=i,seed=sd,arm=a,steps=len(obj['steps']),max_atom_step=max(x['atom_step_A'] for x in obj['steps']),max_ortho=max(x['ortho_det_max'] for x in obj['steps']),warning_steps=sum(bool(x['warnings']) for x in obj['steps']),refresh_reset=0.))
    t=SimpleNamespace(**x)
    ob=pose(s,t.T,t.R,17);obs[a]=ob
    assert torch.equal(ob.core_pos,t.core_A)
    q=rawscore(s,t,t.output,ob)
    for k,z in q.items():assert z==v[k],(i,sd,a,k,z,v[k])
   for b,d,t in [(BASE,old,ot),(NEW,new,nt)]:
    chosen,tr,take=policy(batch[b],batch[d]);use=chosen['arm']
    batch[t]=dict(chosen,arm=t,selected=use,trigger=tr,take=take)
    state[t]=state[use];obs[t]=obs.get(use)
    for a in [d,t]:
     batch[a]['total_steps']=batch[b]['steps']+batch[d]['steps']*(tr if a==t else 1)
     batch[a]['total_heads']=batch[b]['heads']+batch[d]['heads']*(tr if a==t else 1)
   info=dict(id=i,seed=sd,parent=int(rows[i]['parent']),N=s.n,stratum=strata(s.n))
   for a,tag in [(BASE,'old'),(NEW,'open')]:
    shape,blocked,dead,caps=flags.get(a,('',0,0,0))
    batch[a].update(blocked_components=blocked,all_blocked=dead,component_sizes=shape)
    info.update({tag+'_sizes':shape,tag+'_blocked':blocked,tag+'_all_blocked':dead,tag+'_capacity':caps})
   info.update(rejected=batch[NEW]['blocked'],terminal_rejected=batch[NEW]['terminal_blocked'],**{a+'_'+k:val(batch[a],k) for a in names for k in ['connected','collision_ok','physical','success']})
   changes.append(info)
   if not batch[BASE]['connected']:closed_rows.append(info)
   # Protein inverse transform only. No stored target is used for scoring.
   frame=PREV/'labels'/f'{i}.pt';assert digest(frame)==rows[i]['label_sha']
   f=saved(frame);origin,axes=f['origin'].double(),f['axes'].double()
   assert (axes.T@axes-torch.eye(3)).abs().max()<1e-6 and torch.linalg.det(axes)>.999999
   for a in names:
    r=batch[a];x=state[a];name=f'{a}_{i}_{sd}'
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
 assert len(closed_rows)==43
 for name,rs in [('PER_TRAJECTORY_RESULTS',[v[a] for v in results for a in names]),('checks/closed_components',closed_rows),('checks/online_decode',calls),('checks/motion',motion),('TRANSITIONS',changes),('structures/CONNECTIONS',edges),('structures/SMILES',smiles)]:
  export(O/(name+'.csv'),rs)
 seen=set();err=0.
 for a in names:
  for mol in Chem.SDMolSupplier(str(root/(a+'.sdf')),sanitize=True,removeHs=False,strictParsing=True):
   name=mol.GetProp('_Name');top,xyz=expected[name]
   assert name not in seen and topo(mol)==top
   seen.add(name)
   err=max(err,float(np.linalg.norm(mol.GetConformer().GetPositions()-xyz,axis=1).max()))
 assert err<.0001 and seen==set(expected)
 dump(O/'checks/verification.json',dict(ok=True,rescored=len(motion),rescore_mismatches=0,protocol=version,records=counts,sanitized=len(seen),max_atom_error_A=err,topology_mismatches=0,prior_pairs=384))
 return results,calls
def calc(res,calls):
 assert len(res)==384 and len(set(v[BASE]['parent'] for v in res))==128
 S=[];P=[];M=[];perf=[]
 def total(data,a,k):return sum(val(v[a],k) for v in data)
 def scopes(v):
  x,y=v[BASE],v[NEW]
  yield 'all';yield 'N'+x['stratum'];yield 'seed'+str(x['seed'])
  if not x['connected']:yield 'old_disconnected'
  if x.get('all_blocked'):yield 'old_dead'
  if x['connected'] and y['connected']:yield 'both_connected'
  if y['blocked']:yield 'any_veto'
 pools=defaultdict(list)
 for v in res:
  for k in scopes(v):pools[k].append(v)
 for tag,data in pools.items():
  n=len(data)
  for a in names:
   summary={k:total(data,a,k) for k in metrics}
   S.append(dict(scope=tag,arm=a,n=n,parents=len(set(x[a]['parent'] for x in data)),**summary,**{k+'_pct':100*v/n for k,v in summary.items()},
    complete=total(data,a,'complete'),trigger=total(data,a,'trigger'),take=total(data,a,'take'),steps=total(data,a,'total_steps'),heads=total(data,a,'total_heads')))
  for l,r in contrasts:
   P.extend(pair([x[l] for x in data],[x[r] for x in data],tag,l+' - '+r,metrics))
  for a in [BASE,NEW]:
   singles=[v[a] for v in data];broken=[v for v in singles if not v['connected']]
   M.append(dict(scope=tag,arm=a,n=n,disconnected=len(broken),any_blocked=sum(bool(v.get('blocked_components')) for v in broken),all_blocked=sum(val(v,'all_blocked') for v in broken),veto_trajectories=sum(bool(v.get('blocked')) for v in singles),veto_attempts=sum(val(v,'blocked') for v in singles),terminal_veto_trajectories=sum(bool(v.get('terminal_blocked')) for v in singles),terminal_veto_attempts=sum(val(v,'terminal_blocked') for v in singles),fallbacks=sum(val(v,'fallbacks') for v in singles),
    connected_collisions=sum(v['connected'] and not v['collision_ok'] for v in singles),
    recovered=sum(v[NEW]['connected']>v[BASE]['connected'] for v in data),lost=sum(v[NEW]['connected']<v[BASE]['connected'] for v in data),
    endpoint_changed=sum(set(json.loads(v[BASE]['output']))!=set(json.loads(v[NEW]['output'])) for v in data if v[NEW]['complete'])))
 assert [(total(res,a,'success'),total(res,a,'physical')) for a in (BASE,old,ot)]==[(219,235),(238,261),(246,264)]
 export(O/'SUMMARY.csv',S);export(O/'PAIRED.csv',P);export(O/'MECHANISM.csv',M)
 times=list(map(json.loads,open(O/'logs/performance.jsonl')))
 wall={BASE:float(next(r['motion_wall_s'] for r in listed(H/'PERFORMANCE.csv') if r['arm']==BASE)),old:float(next(r['refine_s'] for r in listed(W/'PERFORMANCE.csv') if r['arm']==ORW))}
 for a,b in [(NEW,NEW),(new,NRW)]:wall[a]=sum(r['wall_s'] for r in times if r['arm']==b)
 for a,d,t in [(BASE,old,ot),(NEW,new,nt)]:
  share=sum(v[t]['trigger']*v[d]['pack_share_s'] for v in res)/sum(v[d]['pack_share_s'] for v in res)
  wall[t]=wall[a]+share*wall[d]
  for method,tm in [(a,wall[a]),(d,wall[a]+wall[d]),(t,wall[t])]:
   perf.append(dict(arm=method,kind='archived' if a==BASE else 'new',wall_basis='pack_share_estimate' if method==t else 'measured',single_wall_s=wall[a],increment_s=tm-wall[a],total_s=tm,n=384,steps=total(res,method,'total_steps'),heads=total(res,method,'total_heads'),ms_per_plan=tm*1000/384,
    refinements=0 if method==a else total(res,t,'trigger') if method==t else total(res,d,'complete')))
 export(O/'PERFORMANCE.csv',perf)
 timing=[]
 for stage in ['T1','provisional','all']:
  for algo in ['forest','forest_open']:
   xs=[float(r[algo+'_ms']) for r in listed(O/'checks/decode_timing.csv') if r['stage']==stage or stage=='all']
   timing.append(dict(source='same archived logits',algorithm=algo,stage=stage,n=len(xs),median_ms=np.median(xs),p95_ms=np.percentile(xs,95),mean_ms=np.mean(xs)))
  xs=[v['decode_ms'] for v in calls if stage=='all' or (v['k']==17)==(stage=='T1')]
  timing.append(dict(source='online OPEN',algorithm='forest_open',stage=stage,n=len(xs),median_ms=np.median(xs),p95_ms=np.percentile(xs,95),mean_ms=np.mean(xs)))
 export(O/'checks/decode_summary.csv',timing)
 def diff(l,r,k):return next(v for v in P if v['comparison']==l+' - '+r and v['metric']==k and v['scope']=='all')
 factors=dict(significant_connectivity=diff(NEW,BASE,'connected')['lo95']>0,
  all_physical_and_success_positive=all(diff(l,r,k)['net']>0 for l,r in contrasts for k in ['physical','success']),
  collision_noninferior_counts=all(diff(l,r,'collision_ok')['net']>=0 for l,r in contrasts),
  no_serious_guard=not (O/'STOP.json').exists(),single_pass_wall_no_increase=wall[NEW]<=wall[BASE],deployment_wall_no_increase=wall[nt]<=wall[ot])
 candidate=(NEW if all(factors.values()) else BASE)+' + T15_ORIGNOISE(TRIG)'
 dump(O/'checks/decision.json',dict(factors=factors,chosen=candidate))
 note('按预登记条件选择 '+candidate+'。各项判断见 checks/decision.json。仅开发集，不触及官方测试。')
 progress('VERIFIED',chosen=candidate)
if __name__=='__main__':calc(*collect())
