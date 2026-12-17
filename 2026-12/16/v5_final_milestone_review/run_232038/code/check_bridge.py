from tree_dp import matching
from tree_decode import domain
from collections import defaultdict
import numpy as np
def bridge(s,edges):
 # Exact feasibility CSP, allowing parallel links and cycles. Arc consistency
 # prunes incompatible directions, then condition on one fragment if needed.
 p=domain(s);inc=defaultdict(list);arcs=[]
 for e in edges:
  a,b=p.ends[e];i,u=a;j,v=b
  arcs.append((i,len(inc[i]),j,len(inc[j]),p.options[e]))
  inc[i].append(u);inc[j].append(v)
 domains={i:matching(p,i,tuple(inc[i])) for i in inc}
 def feasible(d):
  if any(not len(v) for v in d.values()):return False
  while True:
   changed=False
   for i,u,j,v,pairs in arcs:
    a=d[i][:,u];b=d[j][:,v]
    ok=pairs[np.isin(pairs[:,0],a)&np.isin(pairs[:,1],b)]
    if len(ok)==0:return False
    for f,x,col in [(i,a,0),(j,b,1)]:
     keep=np.isin(x,ok[:,col])
     if not keep.all():d[f]=d[f][keep];changed=True
   if not changed:break
  if all(len(x)==1 for x in d.values()):return True
  k=min((f for f in d if len(d[f])>1),key=lambda f:len(d[f]))
  return any(feasible({**d,k:d[k][j:j+1]}) for j in range(len(d[k])))
 return feasible(domains)
