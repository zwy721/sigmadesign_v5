"""CPU-only paired analysis and unmodified raw molecule export. No model calls."""
from common_io import *
from pathway import *
from collections import Counter
import gzip
from contextlib import ExitStack
from functools import lru_cache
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

from tree_decode import check
def grp(r):return r['parent'],r['seed']
def topology(r):
 if not r['complete']:return 'missing'
 return ('connected' if r['connected'] else 'disconnected')+('_cycle' if r['cycles'] else '_tree' if r['connected'] else '_forest')
def stats(allrows):
 summary=[];mechanism=[];pairs=[];trans=[]
 panels=defaultdict(dict)
 for r in allrows:panels[r['arm']][grp(r)]=r
 old='OLD18_ORIG';orig='EDM25_ORIG'
 keys=set(panels[orig])
 eligible={k for k,r in panels[B].items() if r['eligible']}
 high={k for k,r in panels[orig].items() if r['N']>=7}
 assert len(high)==102
 scopes={'all':keys,'lock_eligible':eligible,'lock_eligible_ref_common':{k for k in eligible if panels[REF][k]['complete']},
 'first32':{k for k in keys if panels[B][k]['panel']=='first32'}}
 for st in ['2-3','4-6','7+']:
  scopes['N'+st]={k for k in keys if panels[B][k]['stratum']==st}
 for sd in proto['seeds']:scopes['seed'+str(sd)]={k for k in keys if k[1]==sd}
 for top in set(r['topology'] for r in panels[orig].values()):
  scopes['original_'+top]={k for k,r in panels[orig].items() if r['topology']==top}
 comparisons=proto['comparisons']+[[a+'_T2',a] for a in (A,B)]
 if NOISE in panels:
  panels['REF_EDM25']={k:panels[REF][k] for k in high}
  comparisons+=[[NOISE,'REF_EDM25'],[FIFTY,NOISE],[FIFTY,'REF_EDM25']]
 measures=['success','physical','complete','all_atoms','valid','connected','geometry','absolute','ok_target','ok_direction','ok_nonbond','ok_protein','ok_overlap','collision_ok','region_ok','last_success','last_physical','template_only_change','endpoint_change']
 for name,st in scopes.items():
  for a,table in panels.items():
   if a in [NOISE,FIFTY,'REF_EDM25'] and name!='N7+':continue
   rr=[table[k] for k in sorted(st)]
   if not rr:continue
   n=len(rr);done=sum(t['complete'] for t in rr)
   rec=dict(scope=name,arm=a,parents=len(set(v['parent'] for v in rr)),n=n,source='Stage 1 reused' if a=='REF_EDM25' else rr[0]['role'])
   for k in measures:
    total=sum(val(x,k) for x in rr);rec[k]=total;rec[k+'_pct']=total*100/n
   summary.append(rec)
   decomp={k+'_fail':done-rec[k] for k in ['valid','connected','absolute','ok_target','ok_direction','ok_nonbond','ok_overlap','ok_protein','collision_ok','region_ok']}
   mechanism.append(dict(scope=name,arm=a,n=n,missing=n-done,complete=done,**decomp,
    status=json.dumps(Counter(x['status'] for x in rr)),cycles=sum(x['cycles']>0 for x in rr),physical_fail_direction=sum(x['physical'] and not x['ok_direction'] for x in rr),
    wins_terminal=sum(x['success'] and not x['last_success'] for x in rr),losses_terminal=sum(x['complete'] and x['last_success'] and not x['success'] for x in rr),
    pass_to_fail_fixed_template=sum(x['complete'] and x['template_only_change'] and x['last_success'] and not x['success'] for x in rr)))
  for a,b in comparisons:
   if not st or not st<=panels[a].keys() or not st<=panels[b].keys():continue
   l,r=[[panels[v][k] for k in sorted(st)] for v in (a,b)]
   pairs.extend(pair(l,r,name,a+' - '+b,measures[:14]))
  if st:
   for a in [C,REF,NOISE,FIFTY]:
    if a not in panels or not st<=panels[a].keys():continue
    sub=[panels[a][k] for k in sorted(st)]
    pairs.extend(pair(sub,[dict(r,success=r.get('last_success',0),physical=r.get('last_physical',0)) for r in sub],name,a+' terminal - last',['success','physical']))
 for a,b in comparisons:
  for k in sorted(panels[a].keys()&panels[b].keys()):
   l=panels[a][k];r=panels[b][k]
   trans.append(dict(id=l['id'],parent=l['parent'],seed=l['seed'],N=l['N'],comparison=a+' - '+b,
    from_topology=r['topology'],to_topology=l['topology'],before=r['success'],after=l['success'],delta=l['success']-r['success'],delta_physical=l['physical']-r['physical'],
    old_graph=r.get('output',''),new_graph=l.get('output',''),before_fail=r['reason'],after_fail=l['reason']))
 export(O/'SUMMARY.csv',summary);export(O/'TRANSITIONS.csv',trans);export(O/'MECHANISM.csv',mechanism);export(O/'PAIRED.csv',pairs)
 for s in summary:
  if s['scope']=='all' or s['scope']=='N7+':print(s['scope'],s['arm'],*[s[k] for k in ('n','complete','connected','physical','collision_ok','success')])
def collect():
 guardfiles()
 c.archive=PREV;setup('cpu',net=False)
 gate=readj(O/'checks/stage2_gate.json')
 assert (O/'checks/stage1_complete.json').exists()
 if gate['trigger']:assert (O/'checks/stage2_complete.json').exists()
 oldarms=['EDM25','OLD18','REF25','LOCK25']
 new=[B,A,C,REF]+([NOISE,FIFTY] if gate['trigger'] else [])
 arms=[a+'_ORIG' for a in oldarms]+new+[A+'_T2',B+'_T2']
 tables=[];smiles=[];edges=[];count=Counter();alerts=[];history=listed(O/'checks/ARCHIVE.csv')
 hist={(int(r['id']),int(r['seed']),r['arm']):r for r in history}
 with ExitStack() as stack:
  sdfs={a:stack.enter_context((O/'structures'/f'{a}.sdf').open('w')) for a in arms}
  log=stack.enter_context(gzip.open(O/'structures/GRAPHS.jsonl.gz','wt'))
  for i in proto['first32']+proto['next96']:
   s=sample(i);m=rows[i]
   # Only the inverse protein coordinate frame, after sampling.
   path=PREV/'labels'/f'{i}.pt';assert digest(path)==m['label_sha']
   meta=saved(path);frame=(None,meta['origin'].double(),meta['axes'].double())
   for sd in proto['seeds']:
    init=hash_t(*prior(i,sd,False))
    for arm in arms:
     if arm in [NOISE,FIFTY] and s.n<7:continue
     old=arm.endswith('_ORIG');aux=arm.endswith('_T2')
     a=arm.removesuffix('_ORIG').removesuffix('_T2')
     if old:
      raw=readj(H/'samples'/a/(pkey(i,sd)+'.json'));path=H/'samples'/a/(pkey(i,sd)+'.pt')
      r=raw['row'].copy();r.update(output=json.dumps(raw['output']),last=json.dumps(raw['last']))
     else:
      raw=readj(loc(a,i,sd));path=loc(a,i,sd).with_suffix('.pt')
      assert raw['protocol']==version
      r=raw['row'].copy()
      if aux and r['complete']:
       if 'T2' in raw:r.update(raw['T2'])
       else:r=dict(id=i,parent=int(m['parent']),seed=sd,N=s.n,status='T2_build_failure',error=raw['T2_error'],complete=0,physical=0,success=0,init=init)
     assert init==r['init'] and r['seed']==sd
     r.update(arm=arm,stratum=m['stratum'],panel=m['panel'],complex=int(m['complex']),role='diagnostic' if arm.startswith('REF') else 'auxiliary' if aux else 'history' if old else 'primary')
     name=f'{arm}_{i}_{sd}'
     entry=dict(name=name,arm=arm,id=i,parent=r['parent'],seed=sd,N=s.n,success=r['success'],physical=r['physical'],status=r['status'])
     row=dict(**entry,record='',smiles='',export=r['error'])
     if r['complete']:
      activate(a)
      v=saved(path);T,R=v['T'],v['R'];sel=v['T2' if aux else 'output']
      assert r['terminal']==hash_t(T,R) and json.loads(r['output'])=={str(k):v for k,v in sel.items()}
      ob=pose(s,T,R,r['steps']);assert torch.equal(ob.core_pos,v['core_A'])
      q=rawscore(s,SimpleNamespace(T=T,R=R),sel,ob)
      assert all(q[k]==r[k] for k in q)
      r['cycles']=len(sel)-s.n+components(s,sel)
      if not old:
       check(s,sel)
       assert r['cycles']==0 and r['steps']==len(c.ts)-1
       if aux:assert set(v['output'])<=set(sel)
       if a in fixed:
        assert all(d['hash']==r['locked_hash'] for d in raw['decisions'].values()) and r['locked_checks']==r['steps']
        if a==C:assert set(sel)==set(assess.signature(readj(loc(B,i,sd))['output']))
        else:
         ref=readj(H/'checks/reference_endpoints.json')[str(i)]
         assert set(tuple(s.atoms[e].tolist()) for e in sel)=={(u,w) for u,w,z in ref}
       for j,x in enumerate(raw['steps']):
        assert x['pre']==(init if not j else raw['steps'][j-1]['post']) and x['reset_A']==0
        assert x['reverse']==rng(i,sd,j,'reverse') and x['t']==float(c.ts[j]) and x['noise']==float(c.ns[j])
        assert x['dt']==float(c.ts[j]-c.ts[j+1]) and x['ortho_det_max']<.001
        if x['warnings'] and not aux:alerts.append(dict(arm=arm,id=i,seed=sd,step=j,warning=x['warnings']))
      block,smi,status,world=molecule(s,r,ob.core_pos,sel,frame,name)
      count[arm]+=1;sdfs[arm].write(block)
      row.update(record=count[arm],smiles=smi,export=status)
      r.update(sdf=f'structures/{arm}.sdf',sdf_record=count[arm],SMILES=smi)
      details=graph_details(s,sel,ob)
      edges.extend([{**entry,**e} for e in details])
      entry.update(body_keys=s.keys,atom_fragment=s.f.tolist(),selected=sel,patterns=options(s,sel),edges=details,world_A=world,core_A=ob.core_pos.tolist())
     r['reason']=','.join(k for k in ['valid','connected','absolute','ok_target','ok_direction','ok_nonbond','ok_overlap','ok_protein','region_ok'] if not r[k]) if r['complete'] else r['status']
     r['topology']=topology(r);r['cycles']=r.get('cycles',0)
     print(json.dumps(entry,default=lambda v:v.item(),allow_nan=False),file=log)
     tables.append(r);smiles.append(row)
 export(O/'PER_TRAJECTORY_RESULTS.csv',tables);export(O/'structures/SMILES.csv',smiles);export(O/'structures/CONNECTIONS.csv',edges)
 stats(tables)
 perf=[json.loads(l) for l in (O/'logs/performance.jsonl').read_text().splitlines()]
 timing=[]
 for a in arms:
  rr=[t for t in tables if t['arm']==a]
  assert len(rr)==(102 if a in [NOISE,FIFTY] else 384)
  k=a.removesuffix('_T2')
  spent=lambda u:sum(t['wall_s'] for t in perf if t['arm']==u)
  assert sum(line.strip()=='$$$$' for line in sdfs[a].name and Path(sdfs[a].name).open())==count[a]
  timing.append(dict(arm=a,n=len(rr),complete=count[a],steps=sum(t['steps'] for t in rr),heads=sum(t['heads'] for t in rr),motion_wall_s=spent(k),including_source_s=spent(k)+(spent(B) if a==C else 0),cost_note='archived reuse' if a.endswith('_ORIG') else 'shared T1' if a!=k else 'measured'))
 export(O/'PERFORMANCE.csv',timing)
 if alerts:export(O/'checks/warnings.csv',alerts)
 dump(O/'checks/verification.json',dict(ok=True,records=count,plans=len(tables),nonempty_smiles=sum(bool(r['smiles']) for r in smiles),verified_prior=True,zero_reset_A=True,all_raw_metrics_exact=True,locked_verified=True,acyclic_new=True,alert_steps=len(alerts),sdf_atom_bond_checks=True,max_allowed_roundtrip_A=.0001))
 note('全量终态原始指标复核一致，SDF 逐条回读通过。主结果、辅助读出、参考诊断、离线重判分列。')
if __name__=='__main__':collect()
