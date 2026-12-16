from records import *
from ast import literal_eval
from tree_decode import Problem
def synth(n,edges,capacity_limited):
 # One site per fragment. Hub 0 can accept only one bridge, by H or by pattern.
 cap=np.full(n,2);cap[0]=1 if capacity_limited else 2
 rows=[[[0,1]] for _ in range(n)]
 if not capacity_limited:rows[0]=[[0],[1]]
 ps={i:[frozenset(y) for y in v] for i,v in enumerate(rows)}
 op=np.array([[0,0],[0,1],[1,0],[1,1]])
 p=Problem([],{}, {e:((i,0),(j,0)) for e,(i,j) in enumerate(edges)},{e:op for e in range(len(edges))},{},ps,{f:[0,0] for f in range(n)})
 l=SimpleNamespace(options=[torch.tensor(op+[2*i,2*j]) for i,j in edges],candidate_offsets=[i*2 for i in range(n)],site_atom=torch.arange(n),candidate_site=torch.arange(n).repeat_interleave(2),bodies=[dict(patterns=x) for x in rows])
 return SimpleNamespace(n=n,atoms=torch.tensor(edges),f=torch.arange(n),l=l,treeproblem=p,cap=cap,count=[4]*len(edges))
def cases():
 out=[]
 for mode in listed(O/'checks/modes.csv'):
  sizes=literal_eval(mode['sizes']);m=sizes[-1]
  for j in range(int(mode['count'])):
   # Build all chains except the link from 0 to 1. Outside chains can reach only 0.
   cuts=[m+sum(sizes[:k]) for k in range(len(sizes)-1)]
   edges=[(i-1,i) for i in range(2,sum(sizes)) if i not in cuts]
   np.random.default_rng(112+j).shuffle(edges)
   bad=len(edges);edges+=[(0,1)]+[(0,t) for t in cuts]
   s=synth(sum(sizes),edges,int(mode['capacity']))
   v=np.arange(bad,-len(cuts)-1,-1,dtype=float),zeros(s)
   old=forest(s,v,0);audit=[];new=forest_open(s,v,0,audit=audit)
   shape,_,blocked,_=closed(s,old)
   assert bad in old and blocked and shape==str(sizes)
   assert bad not in new and set(new)==set(range(bad)) and len(audit)==1 and audit[0]['edge']==bad
   out.append(dict(**mode,trial=j,intercepted=1))
 # Merge 0,1 keeps a bridge to 2 but strands 3. Negative witnesses must not be selected.
 s=synth(4,[(0,1),(1,2),(3,0)],1)
 a=[];assert not forest_open(s,(np.array([1.,-22.,-23.]),zeros(s)),0,audit=a) and a[0]['closed']==[[3]]
 s=synth(3,[(0,1),(1,2)],1)
 v=(np.array([0.,-999.]),zeros(s))
 assert list(forest_open(s,v,0))==[0] and not forest_open(s,v,0,[1])
 # Endpoint 1 needs a different option to make the second edge possible.
 s.treeproblem.options[1]=np.array([[0,0]])
 s.l.options[1]=s.l.options[1][:1]
 assert forest_open(s,(np.array([1.,0.]),[np.array([4.,1.,0.,0.]),np.zeros(1)]),0)[0]%2==1
 export(O/'checks/synthetic.csv',out)
 return len(out)
def main():
 progress('CPU_GATE')
 c.archive=PREV;setup('cpu',False);activate(NEW)
 n=cases();assert n==55
 print('synthetic',n,flush=True)
 results=[];valid=[];refs=[];timing=[]
 for f,h in proto['archives'].items():assert digest(f)==h
 panels={(r['arm'],int(r['id']),int(r['seed'])):r for root,a in [(H,BASE),(W,ORW)] for r in listed(root/'PER_TRAJECTORY_RESULTS.csv') if r['arm']==a}
 pol={(int(r['id']),int(r['seed'])):r for r in listed(W/'checks/policy_choices.csv') if r['arm']==ORW and r['policy']=='quality'}
 for ix,(i,sd) in enumerate(tasks()):
  s=sample(i);T,R=prior(i,sd,False)
  obj,x=record(BASE,i,sd);b=obj['row'];assert b['init']==hash_t(T,R)
  rob,y=record(ORW,i,sd);r=rob['row'];assert bool(y)==bool(b['connected'])
  if y:assert r['init']==b['terminal'] and set(y['output'])==set(x['output'])
  for a,w,data in [(BASE,b,x),(ORW,r,y)]:
   src=panels[a,i,sd]
   assert src['status']==w['status']
   if data:
    t=SimpleNamespace(**data);q=rawscore(s,t,t.output,pose(s,t.T,t.R,17))
    for k in metrics:assert q[k]==w[k]==int(src[k]),(i,sd,a,k)
  u,tr,take=policy(b,r)
  assert all(val(u,k)==val(pol[i,sd],k) for k in metrics if k!='geometry')
  valid.append([b['success'],b['physical'],b['connected'],r['success'],r['physical'],u['success'],u['physical']])
  ref,st=record('REF25_REFRESH_T',i,sd)
  if st:
   order=np.random.default_rng(rng(i,sd,0,'open_cpu_order')).permutation(sorted(st['output'])).tolist()
   score=np.full(len(s.atoms),-100.,dtype=float);score[order]=np.arange(len(order))[::-1]
   audit=[];out=forest_open(s,(score,zeros(s)),0.,audit=audit)
   assert len(out)==s.n-1 and not audit and set(out)==set(order)
   refs.append(dict(id=i,seed=sd,N=s.n,order=order,merges=len(order),denied=len(audit)))
  else:assert i==160195 and ref['row']['status']=='reference_capacity'
  # Use only archived development logits for paired timing, no further forward calls.
  path=F/'samples/EDM25'/(pkey(i,sd)+'.pt')
  if path.exists():
   d=saved(path);assert d['id']==i and d['seed']==sd
   v=(d['logits']['diff'].numpy(),[t.numpy() for t in d['logits']['z'].split(s.count)])
   for stage,floor in [('T1',0.),('provisional',cfg['provisional']['join_logit_floor'])]:
    rec=dict(id=i,seed=sd,N=s.n,stage=stage)
    for fn in ([forest,forest_open] if ix%2 else [forest_open,forest]):
     s.__dict__.pop('treeproblem',None)
     tick=time.perf_counter();out=fn(s,v,floor)
     rec[fn.__name__+'_ms']=(time.perf_counter()-tick)*1000
     if fn==forest_open and out:assert not closed(s,out)[1]
    timing.append(rec)
  if (ix+1)%48==0:print('verified',ix+1)
 totals=np.sum(valid,axis=0).tolist()
 assert totals==[219,235,341,238,261,246,264],totals
 assert len(refs)==381
 export(O/'checks/reference_orders.csv',refs);export(O/'checks/decode_timing.csv',timing)
 stats={k:np.percentile([t[k+'_ms'] for t in timing],[50,95]).tolist() for k in ['forest','forest_open']}
 print('timing',len(timing),stats)
 assert len(timing)>0
 report=dict(ok=True,protocol=version,refs=len(refs),merges=sum(r['merges'] for r in refs),rejected=0,synthetic=n,other_component=True,below_floor_witness=True,rematch=True,exclusion=True,timing_ms=stats,timed_calls_per_method=len(timing),archived=totals)
 dump(O/'checks/cpu.json',report)
 note('CPU 门控完成。381 棵完整参考树随机序全部放行，55 个模式合成测试全部拦截，原始分数和两个精修口径复核一致。')
 progress('CPU_PASSED')
if __name__=='__main__':main()
