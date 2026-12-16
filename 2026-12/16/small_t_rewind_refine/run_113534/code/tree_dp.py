"""Exact max-sum forest DP. Local bipartite matchings enumerated only inside one admissible pattern."""
import numpy as np
from collections import Counter,defaultdict
from itertools import product
from functools import lru_cache

def groups(p,edges):
 parent={}
 def find(x):
  parent.setdefault(x,x)
  while parent[x]!=x:x=parent[x]
  return x
 tree=[];extra=[]
 # Maximum spanning forest in option-domain size keeps cyclic conditioning small.
 for e in sorted(edges,key=lambda e:(-len(p.options[e]),e)):
  x,y=(find(a[0]) for a in p.ends[e])
  if x==y:extra.append(e)
  else:tree.append(e);parent[x]=y
 return sorted(tree),sorted(extra)

def max_by(keys,v,n):
 # Stable tie (lowest row or option index).
 best=np.full(n,-np.inf);np.maximum.at(best,keys,v)
 pos=np.full(n,len(v),dtype=np.int64)
 valid=np.flatnonzero((v==best[keys])&np.isfinite(v))
 np.minimum.at(pos,keys[valid],valid)
 return best,pos

def matching(p,f,sites):
 cache=p.__dict__.setdefault('_matching',{})
 key=(f,sites)
 if key in cache:return cache[key]
 need=Counter(sites);rows=set()
 site=p.site_by_direction[f]
 for pat in p.patterns[f]:
  if len(pat)<len(sites):continue
  choices=defaultdict(list)
  for a in pat:choices[int(site[a])].append(int(a))
  if any(len(choices[j])<n for j,n in need.items()):continue
  # Exhaustive small-degree assignment, no truncation. Each direction can be used once.
  for seq in product(*(choices[j] for j in sites)):
   if len(set(seq))==len(seq):rows.add(seq)
 result=np.asarray(sorted(rows),dtype=np.int64).reshape(-1,len(sites))
 cache[key]=result
 return result

def solve(p,edges,w,cycles=False):
 """w is indexed by original edge and option. None means infeasible. -inf masks options."""
 edges=tuple(sorted(edges))
 if not edges:return {},0.
 tree,extra=groups(p,edges)
 if extra and not cycles:raise ValueError('forest required')
 adj=defaultdict(list);cuts=[]
 for e in tree:
  for j,(f,_) in enumerate(p.ends[e]):adj[f].append((e,j))
 for e in extra:
  j=min(range(2),key=lambda j:len(np.unique(p.options[e][:,j])))
  f=p.ends[e][j][0]
  # One extra leaf at each end. Condition on the smaller domain. The first leaf
  # reserves the direction, the opposite one carries the entire edge score.
  cuts.append((e,j,np.unique(p.options[e][:,j])))
  for z,(g,_) in enumerate(p.ends[e]):adj[g].append((e,z))
 weights={e:np.asarray(w[e],dtype=np.float64) for e in edges}
 if any(np.isnan(v).any() or np.isposinf(v).any() for v in weights.values()):raise ValueError('invalid scores')
 visited=set();plan=[]
 def visit(f,incoming=None):
  visited.add(f)
  children=[x for x in sorted(adj[f]) if x[0]!=incoming]
  for e,j in children:
   if e in tree:visit(p.ends[e][1-j][0],e)
  ordered=children if incoming is None else [(incoming,int(p.ends[incoming][1][0]==f))]+children
  mat=matching(p,f,tuple(p.ends[e][j][1] for e,j in ordered))
  plan.append((f,incoming,children,mat))
 for f in sorted(adj):
  if f not in visited:visit(f)
 if any(not len(m) for _,_,_,m in plan):return None,-np.inf
 top=None;opt=-np.inf
 for state in product(*(x[2] for x in cuts)):
  pin={e:(j,a) for (e,j,_),a in zip(cuts,state)}
  dp={};back={};roots=[];ok=True
  for f,inc,children,m in plan:
   value=np.zeros(len(m));proof=[]
   for col,(e,j) in enumerate(children,int(inc is not None)):
    if e in pin and pin[e][0]==j:
     value[m[:,col]!=pin[e][1]]=-np.inf
     continue
    x,y=p.options[e][:,j],p.options[e][:,1-j]
    if e in pin:
     msg=np.where(y==pin[e][1],weights[e],-np.inf);g=None
    else:
     g=p.ends[e][1-j][0];msg=weights[e]+dp[g][y]
    vals,ids=max_by(x,msg,len(p.site_by_direction[f]))
    value+=vals[m[:,col]]
    proof.append((e,g,col,ids,y))
   if not np.isfinite(value).any():ok=False;break
   if inc is None:
    k=int(np.argmax(value));roots.append((f,k,value[k]));where=None
   else:dp[f],where=max_by(m[:,0],value,len(p.site_by_direction[f]))
   back[f]=(m,where,proof)
  if not ok:continue
  total=sum(z[2] for z in roots)
  if total<=opt:continue
  out={}
  def trace(f,k):
   m,_,proof=back[f]
   for e,g,col,ids,y in proof:
    v=int(ids[m[k,col]]);out[e]=v
    if g is not None:trace(g,back[g][1][y[v]])
  for f,k,_ in roots:trace(f,k)
  assert sorted(out)==list(edges)
  top=dict(sorted(out.items()));opt=float(total)
 return top,opt
