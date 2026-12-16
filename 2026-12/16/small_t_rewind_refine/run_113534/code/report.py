"""Independent postprocessing on raw archived/new poses. No model calls."""
from archive import *
from rewind import edgehash
from collections import defaultdict
def xykey(r):return (int(r['id']),int(r['seed']))
def summary(t):
 return {k:sum(val(x,k) for x in t) for k in metrics}
def rate(t):return {k+'_pct':v*100/len(t) for k,v in summary(t).items()}
def select(a,b,key):
 if not b.get('connected'):return a,0,0
 if b[key]:return b,0,0
 take=bool(a['complete'] and (val(a,key) or (a['min_nonbond_A'] or 0)>(b['min_nonbond_A'] or 0)))
 return (a if take else b),1,int(take)
def band(d):
 if d is None:return 'absent'
 return ['0-.8','.8-1.1','1.1-1.45','1.45-1.6','clear'][int(np.searchsorted([.8,1.1,1.45,1.6],d,side='right'))]
def quantile(t,field):
 if not t:return {}
 return {field+'_'+l:float(np.quantile([x[field] for x in t],q)) for q,l in [(.5,'median'),(.95,'p95')]}
def calc(p,methods,winner):
 S=[];P=[];M=[];T=[];D=[];C=[];L=[];policies=[]
 indexes=sorted(p['OLD18_BASE'])
 assert len(indexes)==384 and len(set(v['parent'] for v in p['OLD18_BASE'].values()))==128
 def pairs(l,r,scope,a,b,policy='raw',ms=metrics):
  for v in pair(l,r,scope,a+' - '+b,ms):P.append(dict(policy=policy,**v))
 def tab(rows,scope,a,pol='raw',**kwargs):
  S.append(dict(policy=pol,scope=scope,arm=a,n=len(rows),parents=len(set(x['parent'] for x in rows)),**summary(rows),**rate(rows),**kwargs))
 for a in methods:
  b=spec(a)['base']
  for i in indexes:
   x,y=p[a][i],p[b][i];ready=bool(y.get('connected'))
   x.update(eligible=int(ready),baseline=b,clash_bin=band(y.get('min_nonbond_A')) if ready else 'ineligible')
   if x['complete'] and ready:
    x['radius_delta_A']=x['max_radius_A']-y['max_radius_A']
    x['clearance_delta_A']=x['min_nonbond_A']-y['min_nonbond_A'] if y['min_nonbond_A'] is not None else None
   for pol,target in [('quality','success'),('nonbond','ok_nonbond')]:
    v,tr,take=select(x,y,target)
    x[pol+'_trigger']=tr;x[pol+'_use_refined']=take
    policies.append(dict(arm=a,id=i[0],parent=x['parent'],seed=i[1],policy=pol,triggered=tr,selected=v['arm'],**{k:val(v,k) for k in metrics}))
   T.append(dict(arm=a,base=b,id=i[0],seed=i[1],parent=x['parent'],N=x['N'],status=x['status'],eligible=x['eligible'],clash_bin=x['clash_bin'],
       min_before=y.get('min_nonbond_A'),min_after=x.get('min_nonbond_A'),radius_delta_A=x.get('radius_delta_A'),**{k:str(val(y,k))+'->'+str(val(x,k)) for k in metrics}))
 scopes={'all':indexes}
 for name in ['2-3','4-6','7+']:scopes['N'+name]=[j for j in indexes if p['OLD18_BASE'][j]['stratum']==name]
 for sd in proto['seeds']:scopes['seed'+str(sd)]=[i for i in indexes if i[1]==sd]
 for scope,idx in scopes.items():
  for b in base_names:
   t=[p[b][j] for j in idx];tab(t,scope,b,complete=sum(x['complete'] for x in t))
   tab([x if x.get('connected') else {**x,**dict.fromkeys(metrics,0)} for x in t],scope,b,'symmetric_zero')
  for a in methods:
   b=spec(a)['base'];x=[p[a][j] for j in idx];y=[p[b][j] for j in idx]
   y0=[r if r.get('connected') else {**r,**dict.fromkeys(metrics,0)} for r in y]
   tab(x,scope,a,complete=sum(q['complete'] for q in x))
   pairs(x,y,scope,a,b)
   pairs(x,y0,scope,a,b,'symmetric_zero')
   if a=='BEST_RW_X2':pairs(x,[p[winner][j] for j in idx],scope,a,winner)
   for pol,target in [('quality','success'),('nonbond','ok_nonbond')]:
    z=[select(u,v,target)[0] for u,v in zip(x,y)]
    tab(z,scope,a,pol,triggered=sum(t[pol+'_trigger'] for t in x),use_refined=sum(t[pol+'_use_refined'] for t in x))
    pairs(z,y0,scope,a,b,pol)
   live=[(u,v) for u,v in zip(x,y) if v.get('connected')]
   real=[u for u,v in live if u['complete']]
   if live:pairs(*map(list,zip(*live)),scope,a,b,'eligible')
   M.append(dict(scope=scope,arm=a,n=len(x),eligible=len(live),output=len(real),missing=len(x)-len(real),
     reasons=json.dumps(dict(Counter(q['status'] for q in x))),**{k+'_fail':len(real)-v for k,v in summary(real).items()},
     success_new=sum(q['success'] for q in real),success_last=sum(q['last_success'] for q in real),success_source_template=sum(q['same_template_success'] for q in real),
     switch_any=sum(q['switches']>0 for q in real),end_only_changed=sum(q['changed_at_end']>0 for q in real),
     zero_jump=sum(q['start_jump_A']==0 for q in real),
     **{k+'_'+nm:sum(val(u,k)==h and val(v,k)!=h for u,v in live) for k in metrics for h,nm in [(0,'lost'),(1,'gained')]}))
   for f in ['last_success','same_template_success']:
    pairs(x,[dict(q,success=val(q,f)) for q in x],scope,a,f,'rejudge',['success'])
   D.append(dict(arm=a,scope=scope,eligible=len(live),n=len(real),region_net=sum(val(u,'region_ok')-val(v,'region_ok') for u,v in live),
    region_gain=sum(val(u,'region_ok')>v['region_ok'] for u,v in live),region_loss=sum(val(u,'region_ok')<v['region_ok'] for u,v in live),
    **{k:v for field in ('radius_delta_A','com_sum_A','com_mean_A','com_max_A','com_path_A','start_jump_A','max_step_A') for k,v in quantile(real,field).items()}))
   for label in ['0-.8','.8-1.1','1.1-1.45','1.45-1.6','clear']:
    ts=[(u,v) for u,v in live if u['clash_bin']==label];n=len(ts);done=[u for u,v in ts if u['complete']]
    ok=sum(val(u,'ok_nonbond') for u,v in ts)
    C.append(dict(arm=a,scope=scope,clash_bin=label,n=n,output=len(done),nonbond_pass=ok,pass_pct=100*ok/n if n else None,**quantile(done,'clearance_delta_A'),
      **{k+'_'+nm:sum(val(u,k)==h and val(v,k)!=h for u,v in ts) for k in ['ok_nonbond','physical','success'] for h,nm in [(0,'lost'),(1,'gained')]}))
    if ts and label!='clear' and not scope.startswith('seed'):pairs(*map(list,zip(*ts)),scope+'_'+label,a,b,'clash',['ok_nonbond','physical','success'])
  for left,right in [('OLD18_RW_T15_ORIGNOISE','OLD18_RW_T15'),('REF25_RW_T14','REF25_SDE_T14'),('OLD18_RW_T15','OLD18_RW_T07'),('OLD18_RW_T27','OLD18_RW_T15'),('REF25_RW_T14','REF25_RW_T07')]:
   pairs([p[left][j] for j in idx],[p[right][j] for j in idx],scope,left,right)
   for label in ['0-.8','.8-1.1','1.1-1.45','1.45-1.6']:
    sub=[j for j in idx if p[left][j]['clash_bin']==label]
    if sub and scope in ['all','N7+']:pairs([p[left][j] for j in sub],[p[right][j] for j in sub],scope+'_'+label,left,right,'clash',['ok_nonbond','physical','success'])
 for f,t in [('SUMMARY',S),('PAIRED',P),('MECHANISM',M),('TRANSITIONS',T),('checks/policy_choices',policies),('checks/radial_drift',D),('checks/clash_severity_transitions',C)]:
  export(O/(f+'.csv'),t)


def collect():
 guardfiles();c.archive=PREV;setup('cpu',False)
 assert readj(O/'PROGRESS.json')['stage'] in ('INFERENCE_COMPLETE','COMPLETED')
 for f,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/f)==h
 for f,h in proto['hashes'].items():assert digest(H/f)==h
 winner=readj(O/'checks/gate.json')['winner']
 methods=arms+(['BEST_RW_X2'] if winner else [])
 p=defaultdict(dict);rows_all=[];smiles=[];edges=[];alerts=[];motions=[]
 with ExitStack() as stack:
  files={a:stack.enter_context((O/'structures'/f'{a}.sdf').open('w')) for a in base_names+methods}
  graph=stack.enter_context(gzip.open(O/'structures/GRAPHS.jsonl.gz','wt'))
  counts=Counter()
  for i in proto['first32']+proto['next96']:
   s=sample(i)
   label=PREV/'labels'/f'{i}.pt'
   assert digest(label)==rows[i]['label_sha']
   # Only the inverse protein frame is used here, after all sampling is finished.
   meta=saved(label);frame=(None,meta['origin'].double(),meta['axes'].double())
   for sd in proto['seeds']:
    for a in base_names+methods:
     activate(a);g=spec(a);key=i,sd
     if a in base_names:
      r,v=load_base(a,i,sd)
      r.update(eligible=int(r.get('connected',0)),baseline=a)
     else:
      raw=readj(loc(a,i,sd));r=raw['row']
      assert raw['protocol']==version
      prior=p[winner if a=='BEST_RW_X2' else g['base']][key]
      v=None
      if r['complete']:
       v=saved(loc(a,i,sd).with_suffix('.pt'))
       assert prior['terminal']==r['source'] and r['steps']==g['terminal']-g['start']
       assert set(json.loads(prior['output']))==set(json.loads(r['output']))
       assert not g['forward'] and r['init']==r['source'] and r['start_jump_A']==0 or g['forward'] and r['start_jump_A']>0
       assert r['locked_hash']==edgehash(s,v['output'])
       assert sorted(map(int,raw['decisions']))==g['refresh']+[g['terminal']]
       for d in raw['decisions'].values():
        assert d['reset_A']==0 and d['hash']==r['locked_hash']==edgehash(s,raw_selected(d['graph']))
       last=r['init']
       for j,st in enumerate(raw['steps']):
        k=g['start']+j
        assert st['k']==k and st['pre']==last and st['reset_A']==0 and st['ortho_det_max']<.001
        assert st['native_frame']==rng(i,sd,k,'native_frame') and st['reverse']==rng(i,sd,k,'reverse')
        for fn,id_ in [('t','time'),('dt','dt'),('noise','noise')]:assert st[fn]==g[id_][k]
        last=st['post']
        if st['warnings']:alerts.append(dict(id=i,seed=sd,arm=a,step=k,warnings=st['warnings']))
       assert last==r['terminal'] and len(raw['steps'])==r['steps']
       motions.append(dict(arm=a,id=i,seed=sd,steps=r['steps'],jump_A=r['start_jump_A'],max_ortho=max(st['ortho_det_max'] for st in raw['steps']),locked_hash=r['locked_hash']))
     assert r['arm']==a and r['id']==i and r['seed']==sd and key not in p[a]
     r['role']='reference' if a.startswith('REF') or a=='BEST_RW_X2' and winner.startswith('REF') else 'generation'
     p[a][key]=r;rows_all.append(r)
     name=f'{a}_{i}_{sd}'
     entry=dict(name=name,arm=a,id=i,parent=r['parent'],seed=sd,N=s.n,success=r['success'],physical=r['physical'],status=r['status'])
     sm=dict(**entry,record='',smiles='',export=r['status'])
     if v is not None:
      T,R,sel=v['T'],v['R'],v['output']
      check(s,sel)
      assert hash_t(T,R)==r['terminal'] and sel==raw_selected(json.loads(r['output']))
      ob=pose(s,T,R,g['terminal']);assert torch.equal(ob.core_pos,v['core_A'])
      q=rawscore(s,SimpleNamespace(T=T,R=R),sel,ob)
      assert all(r[k]==z for k,z in q.items())
      block,smi,status,world=molecule(s,r,ob.core_pos,sel,frame,name)
      files[a].write(block);counts[a]+=1
      sm.update(record=counts[a],smiles=smi,export=status)
      r.update(sdf=f'structures/{a}.sdf',record=counts[a],SMILES=smi)
      det=graph_details(s,sel,ob);edges+=[dict(**entry,**e) for e in det]
      entry.update(world_A=world,core_A=ob.core_pos.tolist(),edges=det,atom_fragment=s.f.tolist(),selected=sel,body_keys=s.keys)
     else:assert not r['complete'] and not r['success'] and not r['physical']
     smiles.append(sm)
     print(json.dumps(entry,default=lambda x:x.item(),allow_nan=False),file=graph)
 assert all(len(p[a])==384 for a in base_names+methods)
 calc(p,methods,winner)
 export(O/'PER_TRAJECTORY_RESULTS.csv',rows_all)
 export(O/'structures/SMILES.csv',smiles);export(O/'structures/CONNECTIONS.csv',edges)
 export(O/'checks/movement.csv',motions)
 if alerts:export(O/'checks/warnings.csv',alerts)
 times=[json.loads(l) for l in (O/'logs/performance.jsonl').read_text().splitlines()]
 perf=[];err=0.
 with gzip.open(O/'structures/GRAPHS.jsonl.gz','rt') as stream:graphs={t['name']:t for t in map(json.loads,stream)}
 for a in base_names+methods:
  rr=list(p[a].values());wall=sum(t['wall_s'] for t in times if t['arm']==a)
  perf.append(dict(arm=a,n=len(rr),output=counts[a],refine_steps=sum(t['steps'] for t in rr) if wall else 0,refine_heads=sum(t['heads'] for t in rr) if wall else 0,refine_s=wall,refined_per_min=counts[a]*60/wall if wall else None))
  n=0
  for mol in Chem.SDMolSupplier(str(O/'structures'/f'{a}.sdf'),sanitize=False,removeHs=False,strictParsing=True):
   g=graphs[mol.GetProp('_Name')];n+=1
   assert g['arm']==a and mol.GetNumAtoms()==len(g['world_A'])
   err=max(err,float(np.linalg.norm(mol.GetConformer().GetPositions()-g['world_A'],axis=1).max()))
   assert all(mol.GetBondBetweenAtoms(e['atom_a'],e['atom_b']) is not None for e in g['edges'])
  assert n==counts[a]
 assert err<1.e-4 and len(graphs)==len(rows_all)
 export(O/'PERFORMANCE.csv',perf)
 verify=dict(ok=True,plans=len(rows_all),records=counts,structures=sum(counts.values()),smiles=sum(bool(s['smiles']) for s in smiles),max_world_roundtrip_A=err,
   warning_steps=len(alerts),max_ortho=max(x['max_ortho'] for x in motions),motion_steps=sum(x['steps'] for x in motions),
   unchanged_start_A=max(x['jump_A'] for x in motions if not spec(x['arm'])['forward']),time_noise_exact=True,endpoint_lock=True,original_quality_exact=True,refresh_reset_A=0.)
 dump(O/'checks/verification.json',verify);print(verify)
 note('终态原评分、端点、时间、初态与磁盘 SDF 坐标回读核验通过。')
if __name__=='__main__':collect()
