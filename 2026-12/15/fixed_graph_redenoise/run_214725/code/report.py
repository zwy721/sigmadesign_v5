"""CPU-only paired analysis and unmodified raw molecule export. No model calls."""
from common_io import *
from pathway import *
from collections import Counter
import gzip
from contextlib import ExitStack
from functools import lru_cache
def cohort():
 return [*proto['first32'],*proto['next96']]
def available():
 return list(proto['arms'])+([REF] if (O/'checks/reference_complete.json').exists() else [])
def setup_read():
 c.archive=PREV;c.sample.cache_clear();setup('cpu',net=False)
@lru_cache(3)
def metadata(i):
 p=PREV/'labels'/f'{i}.pt'
 assert digest(p)==rows[i]['label_sha']
 f=saved(p)
 s=sample(i)
 assert tuple(r['body'] for r in f['fragments'])==s.keys
 # Read only discrete atom endpoints in the frozen layout. Ignore conformations and soft template labels.
 pairs={(tuple(s.l.ends[a]),tuple(s.l.ends[b])):e for e,(a,b) in enumerate(s.l.pairs.tolist())}
 ref={}
 for r in f['targets']['bonds']:
  a,b=map(tuple,r['ends'])
  e=pairs[a,b]
  ref[tuple(s.atoms[e].tolist())]='SINGLE'
 offsets=np.cumsum([0]+[len(b['q']) for b in s.l.bodies])
 for r in f['targets']['unreachable']:
  pair=tuple(sorted(int(offsets[b])+u for b,u in r['atoms']))
  assert pair not in ref
  ref[pair]=r['bond']
 assert len(ref)==int(rows[i]['truth'])
 return ref,f['origin'].double(),f['axes'].double()
def reference(i):return sample(i).keys,metadata(i)[0]
assess.reference=reference
def emit_endpoints():
 assert (O/'checks/primary_complete.json').exists()
 setup_read()
 out={i:[[a,b,z] for (a,b),z in sorted(reference(i)[1].items())] for i in cohort()}
 dump(O/'checks/reference_endpoints.json',out)
def graph_details(s,sel,ob):
 ix=torch.tensor([int(s.off[e])+v for e,v in sel.items()],dtype=torch.long)
 d,l,ca,cb=params(s,ix,ob.core_pos,ob.tips)
 info=[]
 for j,(e,v) in enumerate(sel.items()):
  a,b=s.atoms[e].tolist();fa,fb=s.f[[a,b]].tolist()
  x,y,t=s.l.options[e][v].tolist()
  assert t==1
  info.append(dict(edge=e,option=v,atom_a=a,atom_b=b,fragment_a=fa,fragment_b=fb,
                   port_a=x,port_b=y,local_port_a=x-s.l.candidate_offsets[fa],local_port_b=y-s.l.candidate_offsets[fb],
                   bond='SINGLE',length_A=float(d[j]),target_A=float(l[j]),error_A=float(abs(d[j]-l[j])),
                   cos_a=float(ca[j]),cos_b=float(cb[j]),evaluated_a=bool(s.rank[fa]>=2),evaluated_b=bool(s.rank[fb]>=2)))
 return info
def molecule(s,r,x,sel,frame,name):
 ref,origin,axes=frame
 xyz=x.double()@axes.T+origin
 assert (axes.T@axes-torch.eye(3)).abs().max()<1e-6 and torch.linalg.det(axes)>.999999
 assert torch.allclose((xyz-origin)@axes,x.double(),atol=1e-7,rtol=1e-7)
 mol=assess.compose(s,sel,xyz)
 raw=Chem.Mol(mol)
 status=str(Chem.SanitizeMol(mol,catchErrors=True))
 assert status==r['sanitize']
 if status!='SANITIZE_NONE':mol=raw
 mol.SetProp('_Name',name)
 try:
  smi=Chem.MolToSmiles(mol,canonical=True,isomericSmiles=True)
  info='sanitized' if r['valid'] else 'raw_unsanitized'
 except Exception as exc:smi='';info='smiles_error '+str(exc)
 # V2000 coordinates round to 1e-4 A. Also serialize the exact XYZ in JSONL.
 mol.GetConformer().Set3D(True)
 block=Chem.MolToMolBlock(mol,kekulize=False)
 restored=Chem.MolFromMolBlock(block,sanitize=False,removeHs=False,strictParsing=True)
 assert restored is not None and restored.GetNumAtoms()==len(x)
 assert np.max(np.abs(restored.GetConformer().GetPositions()-xyz.numpy()))<.0001
 for e in sel:assert restored.GetBondBetweenAtoms(*s.atoms[e].tolist()) is not None
 for key in ['arm','id','complex','parent','seed','N','status','success','physical','connected','valid','geometry','collision_ok','region_ok','output_hash','output']:
  block+=f'>  <{key}>\n{r[key]}\n\n'
 block+=f'>  <SMILES>\n{smi}\n\n>  <FRAME>\nprotein world angstrom\n\n$$$$\n'
 return block,smi,info,xyz.tolist()
def endpoint_rows(arm,ids):
 for i in ids:
  for seed in proto['seeds']:yield readj(loc(arm,i,seed))
def combine(ids,arms,out,with_mols=False):
 data=[];smiles=[];edge_rows=[];counts=Counter();traces=Counter()
 if with_mols:setup_read()
 with ExitStack() as stack:
  if with_mols:
   sdfs={a:stack.enter_context(open(O/'structures'/f'{a}.sdf','w')) for a in arms}
   graphs=stack.enter_context(gzip.open(O/'structures/GRAPHS.jsonl.gz','wt'))
  for i in ids:
   for seed in proto['seeds']:
    examples={a:readj(loc(a,i,seed)) for a in arms}
    orig=examples[B];source=orig['row'];src=assess.signature(orig['output'] or {})
    common=int(source.get('eligible',0))
    assert len({x['row']['init'] for x in examples.values()})==1
    assert examples[C]['row']['complete']==common
    if common:
     assert examples[C]['output']==orig['output']==examples[C]['last']
     for j in range(3):
      assert examples[C]['steps'][j]['post']==examples[E]['steps'][j]['post']
    for arm,u in examples.items():
     assert u['protocol']==version
     r=u['row'];g=proto['grids']['old' if arm==A else 'edm']
     steps=u['steps']
     assert r['id']==i and r['seed']==seed and r['arm']==arm
     assert len(steps)==r['steps'] and r['steps']<=g['terminal']
     for j,y in enumerate(steps):
      assert (y['k'],y['t'],y['dt'],y['noise'],y['guard_phase'])==(j,g['time'][j],g['dt'][j],g['noise'][j],g['guard_phase'][j])
      assert y['pre']==(r['init'] if j==0 else steps[j-1]['post'])
      assert y['reverse']==rng(i,seed,j,'reverse') and y['native_frame']==rng(i,seed,j,'native_frame')
      if arm in fixed:assert y['condition']==r['start_graph']==r['output_hash']
     r.update(source_eligible=common,source_hash=source.get('output_hash',''),
       last=json.dumps(u['last'],separators=(',',':')),output=json.dumps(u['output'],separators=(',',':')),
       max_atom_step_A=max((v['atom_step_A'] for v in steps),default=None),
       max_COM_step_A=max((v['centroid_step_A'] for v in steps),default=None),
       max_rigid_err=max((v['ortho_det_max'] for v in steps),default=None))
     for k in ['steps','heads','connector_nfe','native_batches','encoder_batches','pack_share_s']:
      r['total_'+k]=r[k]+(source[k] if arm in (C,E) else 0)
     r['terminal_state']='missing' if not r['complete'] else ('pass' if r['success'] else 'quality_fail')
     if r['complete']:
      assert r['terminal']==steps[-1]['post'] and r['steps']==g['terminal']
      reason=[m for m in ['valid','connected','absolute','ok_target','ok_direction','collision_ok','region_ok'] if not r[m]]
      assert bool(reason)==(not r['success'])
      r['quality_failures']=','.join(reason)
     if with_mols:
      s=sample(i)
      name=f'{arm}_{i}_{seed}'
      key=dict(name=name,id=i,complex=r['complex'],parent=r['parent'],seed=seed,arm=arm,N=s.n,status=r['status'],success=r['success'],physical=r['physical'])
      entry={**key,'source_hash':r['source_hash'],'start_graph':r['start_graph'],'last':u['last'],'output':u['output'],'body_keys':s.keys,
        'atom_fragment':s.f.tolist(),'state':r['terminal_state'],'error':r['error']}
      if r['complete']:
       activate(arm)
       val=saved(loc(arm,i,seed).with_suffix('.pt'));T,R=val['T'],val['R'];sel=val['output']
       assert val['protocol']==version and hash_t(T,R)==r['terminal'] and graph_id(sel)==r['output_hash']
       obs=pose(s,T,R,r['steps']);st=SimpleNamespace(T=T,R=R)
       assert torch.equal(obs.core_pos,val['core_A'])
       q=rawscore(s,st,sel,obs)
       assert all(q[k]==r[k] for k in ['success','physical','valid','connected','bad_direction','bad_length','region_ok','bond_lengths_A'])
       if arm!=REF:r.update(assess.compare(s,sel,q))
       if common:
        cq=rawscore(s,st,src,obs)
        r.update({'same_c_'+k:cq[k] for k in ['success','physical','absolute','ok_direction','geometry','collision_ok','ok_protein','region_ok','pred_MAE','bad_length','bad_direction']})
        r.update(source_endpoint_changed=int(src.keys()!=sel.keys()),source_template_only_changed=int(src.keys()==sel.keys() and src!=sel))
       edges=graph_details(s,sel,obs)
       edge_rows.extend([{**key,**e} for e in edges])
       graph=options(s,sel)
       block,smi,info,xyz=molecule(s,r,obs.core_pos,sel,metadata(i),name)
       sdfs[arm].write(block);counts[arm]+=1
       r.update(sdf=f'structures/{arm}.sdf',sdf_record=counts[arm],SMILES=smi)
       entry.update(edges=edges,patterns=graph,SMILES=smi,sdf_record=counts[arm],xyz_world_A=xyz,xyz_local_A=obs.core_pos.tolist())
       smiles.append({**key,'state':r['terminal_state'],'record':counts[arm],'smiles':smi,'export':info})
      else:smiles.append({**key,'state':'missing','record':'','smiles':'','export':r['error']})
      print(json.dumps(entry,ensure_ascii=False,default=lambda x:x.item(),allow_nan=False),file=graphs)
     data.append(r)
 if with_mols:
  export(O/'structures/SMILES.csv',smiles);export(O/'structures/CONNECTIONS.csv',edge_rows)
  dump(O/'checks/export_counts.json',dict(records=dict(counts),nonempty_smiles=sum(bool(s['smiles']) for s in smiles),planned=len(smiles),
      raw_xyz='world coordinates, inverse protein frame applied only at export',checks='read SDF block, count atoms, bonds, max |round-trip| <0.0001 A'))
 export(out/'PER_TRAJECTORY_RESULTS.csv',data)
 return data

# All binary rates on their explicitly named denominator. Do not impute lengths for missing terminal states.
fields=['complete','success','physical','all_atoms','valid','connected','buildable','eligible','geometry','absolute',
        'ok_target','ok_direction','ok_nonbond','ok_overlap','ok_protein','collision_ok','region_ok',
        'last_success','last_physical','endpoint_change','template_only_change',
        'same_c_success','same_c_physical','same_c_absolute','same_c_ok_direction','same_c_collision_ok',
        'exact_sym','reference_success','novel_success','source_endpoint_changed','source_template_only_changed']
def aggregate(items,scope,arm):
 n=len(items);count=lambda k:sum(r.get(k,0) or 0 for r in items)
 a=dict(scope=scope,arm=arm,parents=len(set(r['parent'] for r in items)),n=n)
 for k in fields:
  if any(k in r for r in items):a.update({k:count(k),k+'_pct':100*count(k)/n})
 complete=[r for r in items if r['complete']]
 s=[r for r in complete if r['edges']]
 if s:
  a.update(n_edges=count('edges'),mean_length_A=count('distance_sum_A')/count('edges'),pooled_target_MAE_A=count('target_error_sum_A')/count('edges'),
    short_edges=count('short'),long_edges=count('long'),target_bad_edges=count('n_targets_bad'),direction_bad_edges=count('bad_direction'),
    trajectories_with_bonds=len(s),trajectory_target_MAE_A=np.mean([r['pred_MAE'] for r in s]),
    short_paths=sum(r['short']>0 for r in s),long_paths=sum(r['long']>0 for r in s),
    nonbond_paths=sum(r['nonbond_clashes']>0 for r in s),protein_paths=sum(r['pocket_clashes']>0 for r in s),
    direction_bad_paths=sum(r['bad_direction']>0 for r in s),target_bad_paths=sum(r['n_targets_bad']>0 for r in s),
    quality_failures=len(complete)-count('success'),no_terminal=n-len(complete),
    drop_to_fail=sum(r['last_success'] and not r['success'] for r in complete),rise_to_pass=sum(r['success'] and not r['last_success'] for r in complete))
 return a
def val(r,k):return int(r.get(k,0) or 0)
def pair(x,y,scope,index,metrics):
 ids=sorted(set(r['parent'] for r in x))
 assert [(z['parent'],z['id'],z['seed']) for z in x]==[(z['parent'],z['id'],z['seed']) for z in y]
 labels={p:i for i,p in enumerate(ids)}
 wins=np.array([[val(a,k)-val(b,k) for k in metrics] for a,b in zip(x,y)],dtype=float)
 pindex=np.array([labels[r['parent']] for r in x])
 counts=np.bincount(pindex)
 delta=np.zeros((len(ids),len(metrics)))
 np.add.at(delta,pindex,wins)
 rg=np.random.default_rng(81271)
 boot=rg.integers(0,len(ids),size=(10000,len(ids)))
 # Identical parent draws applied to all metrics and all available seeds.
 sampling=np.stack([np.bincount(row,minlength=len(ids)) for row in boot])
 estimates=(sampling@delta)/(sampling@counts)[:,None]
 lower,upper=np.quantile(estimates,[.025,.975],axis=0)
 for j,k in enumerate(metrics):
  yield dict(scope=scope,comparison=index,metric=k,parents=len(ids),n=len(x),left=sum(val(r,k) for r in x),right=sum(val(r,k) for r in y),
   gain=int((wins[:,j]>0).sum()),loss=int((wins[:,j]<0).sum()),unchanged=int((wins[:,j]==0).sum()),net=int(wins[:,j].sum()),
   parent_net_up=int((delta[:,j]>0).sum()),parent_net_down=int((delta[:,j]<0).sum()),pp=100*wins[:,j].mean(),lo95=100*lower[j],hi95=100*upper[j])
def stats(data,arms,out):
 summary=[];pairs=[]
 def cut(scope,cond):
  by={arm:[r for r in data if r['arm']==arm and cond(r)] for arm in arms}
  if not by[A]:return
  for a,items in by.items():summary.append(aggregate(items,scope,a))
  if scope.startswith('own'):return
  order=[(B,A),(C,B),(C,E),(E,B),(C,A)]
  if REF in arms:order.append((REF,C))
  for x,y in order:
   keys=['success','physical','absolute','ok_direction','ok_target','geometry','connected','collision_ok','ok_nonbond','ok_protein','region_ok','last_success']
   if scope.startswith('eligible') and 'same_c_success' in by[x][0]:keys+=['same_c_success','same_c_physical']
   pairs.extend(pair(by[x],by[y],scope,x+'-'+y,keys))
 cut('all',lambda r:True)
 cut('first32',lambda r:r['panel']=='first32')
 cut('eligible',lambda r:r['source_eligible'])
 for st in ['2-3','4-6','7+']:
  cut('N'+st,lambda r:r['stratum']==st)
  cut('eligible_N'+st,lambda r:r['stratum']==st and r['source_eligible'])
 for sd in proto['seeds']:cut('seed'+str(sd),lambda r:r['seed']==sd)
 for a in arms:
  own=[r for r in data if r['arm']==a and r.get('eligible',0)]
  if own:summary.append(aggregate(own,'own_buildable_connected',a))
 if REF in arms:
  good={(r['id'],r['seed']) for r in data if r['arm']==REF and r['complete']}
  cut('eligible_ref_intersection',lambda r:r['source_eligible'] and (r['id'],r['seed']) in good)
 export(out/'SUMMARY.csv',summary);export(out/'PAIRED.csv',pairs)
 print('Arm  n complete eligible valid connected geometry physical success')
 for r in summary:
  if r['scope']=='all':print(r['arm'],*[r.get(k) for k in 'n complete eligible valid connected geometry physical success'.split()])
 for r in pairs:
  if r['scope']=='all' and r['metric']=='success':print(r['comparison'],r['gain'],r['loss'],*[round(r[k],2) for k in ('pp','lo95','hi95')])
def performance(data,arms,out):
 times=[json.loads(line) for line in (O/'logs/performance.jsonl').read_text().splitlines()]
 wall=Counter()
 for t in times:wall[t['arm']]+=t['wall_s']
 lines=[]
 for arm in arms:
  u=[r for r in data if r['arm']==arm]
  extra=wall[B] if arm in (C,E) else 0.
  total=wall[arm]+extra
  full=[r for r in u if r['complete']]
  row=dict(arm=arm,planned=len(u),complete=len(full),wave_wall_s=wall[arm],source_s=extra,total_wall_s=total,
     per_plan_s=total/len(u),throughput_per_min=60*len(u)/total,peak_worker_MiB=max(t['peak_worker_MiB'] for t in times if t['arm']==arm))
  for k in ['steps','connector_nfe','heads','native_batches','encoder_batches']:
   row[k]=sum(r[k] for r in u)
   row['plan_'+k]=sum(r['total_'+k] for r in u)
   if k in ['steps','connector_nfe','heads']:
    row['full_'+k]=sorted(set(r['total_'+k] for r in full))
  lines.append(row)
 export(out/'PERFORMANCE.csv',lines)
def main(cmd):
 if cmd=='endpoints':return emit_endpoints()
 if not (O/'checks/primary_complete.json').exists():
  assert cmd=='analyze'
  ids=proto['first32']
  out=O/'checks/pilot'
 else:ids=cohort();out=O
 out.mkdir(exist_ok=True)
 arms=available()
 data=combine(ids,arms,out,cmd=='export')
 stats(data,arms,out)
 if out==O:performance(data,arms,out)
if __name__=='__main__':main(sys.argv[1])
