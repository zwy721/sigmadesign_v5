from pathway import *
from tree_decode import domain,assign,target_edges,capacity,check,groups,solve
from itertools import product
from logit_d import Problem
import pathlib
def brute(p,edges,z):
 best=-np.inf
 for seq in product(*(range(len(z[e])) for e in edges)):
  take=defaultdict(list)
  for e,k in zip(edges,seq):
   for (f,_),a in zip(p.ends[e],p.options[e][k]):take[f].append(a)
  if all(len(set(a))==len(a) and any(set(a)<=r for r in p.patterns[f]) for f,a in take.items()):
   best=max(best,sum(float(z[e][k]) for e,k in zip(edges,seq)))
 return best
def verify(p,E,z):
 opt,score=solve(p,E,z,True);expect=brute(p,E,z)
 assert np.isclose(score,expect,atol=1e-9,rtol=1e-10),(score,expect)
 assert (opt is None)==(expect==-np.inf)
 if opt is not None:
  occupancy(p,opt);assert abs(sum(float(z[e][k]) for e,k in opt.items())-expect)<1e-8
 assert solve(p,list(reversed(E)),z,True)[0]==opt
 return int(opt is not None)
def unit_tests():
 rg=np.random.default_rng(8812);tests=[]
 for i in range(84):
  n=int(rg.integers(2,7));pair=[(int(rg.integers(j)),j) for j in range(1,n)]
  if i>=64:pair.append((0,n-1))
  pats={f:[frozenset(j for j in range(3) if rg.random()<.78) for _ in range(3)] for f in range(n)}
  opts={e:rg.integers(0,3,(int(rg.integers(1,5)),2)) for e in range(len(pair))}
  z={e:rg.normal(size=len(x)) for e,x in opts.items()}
  p=Problem([],{},dict(enumerate([((a,0),(b,0)) for a,b in pair])),opts,z,pats,{f:[0,0,0] for f in pats})
  tests.append(dict(case=i,kind='tree' if i<64 else 'cycle',feasible=verify(p,list(opts),z)))
 return tests
def old(a,i,seed):
 path=H/'samples'/a/(pkey(i,seed)+'.json')
 raw=readj(path)
 assert raw['protocol']==proto['old_protocol']
 return raw,saved(path.with_suffix('.pt')) if raw['row']['complete'] else None
def rowcheck(a,i,seed,init):
 s=sample(i);activate(a);ts,ns=c.ts,c.ns
 raw,v=old(a,i,seed);r=raw['row'].copy()
 assert r['init']==init and raw['input_sha']==rows[i]['input_sha']
 assert len(raw['steps'])==r['steps']
 for k,u in enumerate(raw['steps']):
  assert u['pre']==(init if not k else raw['steps'][k-1]['post'])
  assert u['reverse']==rng(i,seed,k,'reverse') and u['native_frame']==rng(i,seed,k,'native_frame')
  assert (u['t'],u['dt'],u['noise'])==(float(ts[k]),float(ts[k]-ts[k+1]),float(ns[k]))
 if v is not None:
  assert v['protocol']==raw['protocol'] and r['terminal']==hash_t(v['T'],v['R'])==raw['steps'][-1]['post']
  ob=pose(s,v['T'],v['R'],r['steps']);assert torch.equal(ob.core_pos,v['core_A'])
  assert r['steps']==len(ts)-1 and v['output']==assess.signature(raw['output'])
  q=rawscore(s,SimpleNamespace(**v),v['output'],ob)
  assert all(r[k]==u for k,u in q.items()),[(k,r[k],u) for k,u in q.items() if r[k]!=u]
  r['cycles']=len(v['output'])-s.n+components(s,v['output'])
  r['output']=json.dumps(v['output']);r['last']=json.dumps(v['last'])
  if a=='EDM25':assert assess.final(s,v['logits'])[0]==v['output']
 return r,v
def refs():
 p=H/'checks/reference_endpoints.json'
 assert digest(p)==proto['reference_sha']
 return readj(p)
def check_all():
 c.archive=PREV;setup('cpu',False)
 tests=unit_tests()
 history=[];sol=[];ref=refs();nreal=0
 for i in proto['first32']+proto['next96']+[j for j,_ in proto['engineering']]:
  s=sample(i)
  eng=rows[i]['split']=='train'
  if not eng:edges=target_edges(s,ref[str(i)])
  for sd in ([dict(proto['engineering'])[i]] if eng else proto['seeds']):
   init=hash_t(*prior(i,sd,False))
   for a in (['OLD18','EDM25'] if eng else ['OLD18','EDM25','REF25','LOCK25']):
    row,v=rowcheck(a,i,sd,init)
    history.append(row)
    if a=='EDM25':z=[t.numpy() for t in v['logits']['z'].split(s.count)]
    if a=='REF25':
     d=dict(id=i,parent=rows[i]['parent'],seed=sd,old=row['status'],N=s.n)
     if not capacity(s,edges):
      assert i==160195 and s.cap[24]==0
      sol.append(dict(**d,result='capacity'));continue
     if nreal<20 and sd==proto['seeds'][0] and math.prod(len(z[e]) for e in edges)<=3000:
      tests.append(dict(case=i,kind='actual',feasible=verify(domain(s),edges,z)));nreal+=1
     sel=assign(s,edges,z)
     if sel is not None:
      check(s,sel);h=build(s,sel);assert h.sel==sel
     sol.append(dict(**d,result='exact' if sel is not None else 'infeasible',graph=json.dumps(sel)))
 export(O/'checks/ARCHIVE.csv',history);export(O/'checks/reference_dp.csv',sol);export(O/'checks/brute.csv',tests)
 assert nreal>=5 and len(sol)==384
 counts=Counter((x['old'],x['result']) for x in sol)
 assert sum(v for (a,b),v in counts.items() if a=='reference_incompatible')==27
 d=dict(passed=True,random_tree=64,cycles=20,real=nreal,matched=len(tests),counts={str(k):n for k,n in counts.items()},history=len(history))
 dump(O/'checks/tree_dp.json',d);print(d)
 note(f'CPU 复核通过。暴力穷举一致 {len(tests)}/{len(tests)}，含真实参考树 {nreal} 棵。27 条原分配失败中恢复 {counts["reference_incompatible","exact"]} 条。每个可行解经过 occupancy 与 native.build。')
def angles(s,g,obs,base):
 out=[]
 for e,k in g.items():
  a,b=s.atoms[e].tolist()
  _,_,ca,cb=params(s,torch.tensor([s.off[e]+k]),obs.core_pos,obs.tips)
  for u,v,cos in ((a,b,ca[0]),(b,a,cb[0])):
   f=int(s.f[u])
   if cos>=.35 or s.rank[f]<2:continue
   atom=s.mol.GetAtomWithIdx(u);nb=sorted(n.GetIdx() for n in atom.GetNeighbors())
   bt=str(s.mol.GetBondBetweenAtoms(u,nb[0]).GetBondType()) if nb else ''
   cl='deg1_single' if len(nb)==1 and bt=='SINGLE' else 'sp2/arom' if atom.GetIsAromatic() or str(atom.GetHybridization())=='SP2' or bt in ('DOUBLE','AROMATIC') else 'sp3_deg2' if len(nb)==2 and str(atom.GetHybridization())=='SP3' else 'other'
   x=obs.core_pos
   ang=[math.degrees(math.acos(float(torch.dot(unit(x[v]-x[u]),unit(x[j]-x[u])).clamp(-1,1)))) for j in nb]
   out.append(dict(**base,e=e,a=u,b=v,frag=f,size=int((s.f==f).sum()),environment=cl,cos=float(cos),neighbors=nb,angles=ang,angle=ang[0] if ang else None))
 return out
def geometry(s,g,ob):
 # Lexicographic optimization. A separate solve computes a pure direction ceiling.
 p=domain(s);lo={};good={};dirs={}
 for e in g:
  d,l,u,v=params(s,torch.arange(int(s.off[e]),int(s.off[e+1])),ob.core_pos,ob.tips)
  a,b=s.atoms[e]
  if s.rank[s.f[a]]<2:u=torch.ones_like(u)
  if s.rank[s.f[b]]<2:v=torch.ones_like(v)
  lo[e]=torch.minimum(u,v).numpy()
  dirs[e]=(lo[e]>=.35).astype(float)
  good[e]=dirs[e]*((d-l).abs()<=.35).numpy()
 def best(weights):return solve(p,g,weights,True)
 chosen,goal=best(good);_,upper=best(dirs)
 cuts=np.unique(np.concatenate(list(lo.values())))
 left=0;right=len(cuts)
 while left+1<right:
  mid=(left+right)//2
  trial,val=best({e:np.where(lo[e]>=cuts[mid],good[e],-np.inf) for e in g})
  if val==goal:chosen=trial;left=mid
  else:right=mid
 check(s,chosen,True)
 return chosen,int(upper==len(g)),int(goal),float(cuts[left])
@torch.no_grad()
def offline(i):
 s=sample(i);activate('EDM25')
 output=[];ends=[]
 for sd in proto['seeds']:
  for a in ('LOCK25','REF25'):
   raw,v=old(a,i,sd)
   if v is None:continue
   assert v['logits'] is None
   t=SimpleNamespace(i=i,seed=sd,T=v['T'],R=v['R'])
   ob=pose(s,t.T,t.R,24);g=v['output'];p=domain(s)
   _,z=predict([t],24)[0]
   model=assign(s,g,z,True);assert model is not None
   geo,up,matched,cos=geometry(s,g,ob)
   for kind,sel in [('a',g),('b',model),('c',geo)]:
    assert set(sel)==set(g) and hash_t(t.T,t.R)==raw['row']['terminal']
    q=rawscore(s,t,sel,ob)
    assert q['physical']==raw['row']['physical']
    assert q['success']<=int(raw['row']['physical'] and matched==len(g))
    base=dict(arm=a,id=i,parent=int(rows[i]['parent']),seed=sd,mode=kind,N=s.n)
    ends+=angles(s,sel,ob,base)
    output.append(dict(**base,cycles=len(groups(p,g)[1]),terminal=hash_t(t.T,t.R),physical_fail_direction=int(q['physical'] and not q['ok_direction']),direction_ceiling=up,max_joint_edges=matched,best_min_cos=cos,graph=json.dumps(sel),**q))
 dump(O/'offline'/f'{i}.json',dict(rows=output,ends=ends))
 return i
def summarize():
 ids=proto['first32']+proto['next96'];data=[];ends=[]
 for i in ids:
  v=readj(O/'offline'/f'{i}.json');data+=v['rows'];ends+=v['ends']
 assert len(data)==659*3
 export(O/'OFFLINE_DIRECTION_DIAG.csv',data);export(O/'checks/direction_ends.csv',ends)
 common=set.intersection(*({(r['id'],r['seed']) for r in data if r['arm']==a} for a in ['REF25','LOCK25']))
 assert len(common)==280
 summary=[]
 for scope in ['all','shared']:
  for a in ['LOCK25','REF25']:
   for mode in 'abc':
    sub=[r for r in data if r['arm']==a and r['mode']==mode and (scope=='all' or (r['id'],r['seed']) in common)]
    z={k:sum(x[k] for x in sub) for k in ('physical_fail_direction','ok_direction','success','direction_ceiling','physical')}
    summary.append(dict(scope=scope,arm=a,mode=mode,n=len(sub),**z))
    note(f'离线 {scope} {a} {mode}，分母 {len(sub)}，physical 过但方向失败 {z["physical_fail_direction"]}，方向过 {z["ok_direction"]}，完整过 {z["success"]}。')
 export(O/'checks/offline_summary.csv',summary)
 dump(O/'checks/zero_pass.json',dict(ok=True,protocol=version,terminal_reads=659,device='cpu',completed=time.time()))
 print(summary)
if __name__=='__main__':
 guardfiles();t0=time.time()
 try:
  if sys.argv[1]=='verify':check_all()
  else:
   assert readj(O/'checks/tree_dp.json')['passed']
   c.archive=PREV;setup('cpu')
   todo=[i for i in proto['first32']+proto['next96'] if not (O/'offline'/f'{i}.json').exists()]
   with mp.get_context('fork').Pool(6) as pool:
    for j,i in enumerate(pool.imap_unordered(offline,todo),1):
     if j%8==0:print(j,i,time.time()-t0)
   summarize()
  print('wall',time.time()-t0)
 except BaseException:
  dump(O/'STOP.json',dict(stage=sys.argv[1],message=traceback.format_exc()));raise
