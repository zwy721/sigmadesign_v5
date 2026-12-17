from native import *
from logit_d import Problem
from tree_dp import solve,groups
blocked=None
def domain(s):
 if hasattr(s,'treeproblem'):return s.treeproblem
 ends={e:(s.l.ends[x],s.l.ends[y]) for e,(x,y) in enumerate(s.l.pairs.tolist())}
 opts={e:s.l.options[e][:,:2].numpy()-[s.l.candidate_offsets[f] for f,j in pair] for e,pair in ends.items()}
 pats={i:[frozenset(int(v) for v in row) for row in b['patterns']] for i,b in enumerate(s.l.bodies)}
 if blocked is not None:
  pats={i:[p.difference(blocked[b['key']]) for p in pats[i]] for i,b in enumerate(s.l.bodies)}
 sites={i:np.repeat(np.arange(len(b['site'])),np.diff(b['offsets'])).tolist() for i,b in enumerate(s.l.bodies)}
 s.treeproblem=Problem([],{},ends,opts,{},pats,sites)
 return s.treeproblem
def capacity(s,edges):
 return all(n<=s.cap[a] for a,n in Counter(v for e in edges for v in s.atoms[e].tolist()).items())
def check(s,sel,cyclic=False):
 p=domain(s)
 if not cyclic:assert len(sel)<=s.n-1 and not groups(p,sel)[1]
 occupancy(p,sel);options(s,sel)
 if blocked is not None:
  for e,v in sel.items():
   for (f,_),j in zip(p.ends[e],p.options[e][v]):
    assert j not in blocked[s.keys[f]]
def assign(s,edges,z,cycles=False):
 if not capacity(s,edges):return None
 sel,_=solve(domain(s),edges,z,cycles)
 if sel is not None:check(s,sel,cycles)
 return sel
def forest(s,v,floor,banned=()):
 scores,z=v
 assert np.isfinite(scores).all()
 parent=list(range(s.n));sel={};cap=s.cap.copy()
 def find(x):
  while parent[x]!=x:x=parent[x]
  return x
 for e in np.argsort(-scores,kind='stable').tolist():
  if scores[e]<floor:break
  if e in banned:continue
  u,b=s.atoms[e].tolist();i,j=map(find,s.f[[u,b]].tolist())
  if i==j or min(cap[u],cap[b])<=0:continue
  candidate=assign(s,[*sel,e],z)
  if candidate is None:continue
  sel=candidate;parent[i]=j;cap[u]-=1;cap[b]-=1
  if len(sel)==s.n-1:break
 check(s,sel)
 return sel
def target_edges(s,ref):
 lookup={tuple(sorted(x)):e for e,x in enumerate(s.atoms.tolist())}
 assert all(z=='SINGLE' and (a,b) in lookup for a,b,z in ref)
 out=sorted(lookup[a,b] for a,b,_ in ref)
 assert len(out)==s.n-1 and components(s,out)==1
 return out

# Additional feasibility guard. Never feed witnesses back into the output.
def open_components(s,sel,banned=()):
 p=domain(s)
 if not hasattr(p,'_ends_open'):
  p._ends_open=[(x[0],y[0]) for x,y in (p.ends[e] for e in range(len(s.atoms)))]
  p._atoms_open=s.atoms.tolist()
  p._bridge_cache={}
  p._zeros={e:np.zeros(len(p.options[e])) for e in p.ends}
 roots=list(range(s.n))
 cap=s.cap.copy()
 def root(j):
  while roots[j]!=j:j=roots[j]
  return j
 for e in sel:
  a,b=p._atoms_open[e];cap[a]-=1;cap[b]-=1
  i,j=p._ends_open[e];roots[root(i)]=root(j)
 comp=list(map(root,range(s.n)))
 parts={f:[] for f in set(comp)}
 if len(parts)==1:return []
 for e in sel:parts[comp[p._ends_open[e][0]]].append(e)
 left=set(parts)
 # A feasible bridge certifies both components. Unrelated components are
 # disjoint, already feasible, and need not be solved repeatedly.
 for e,(i,j) in enumerate(p._ends_open):
  x,y=comp[i],comp[j]
  if x==y or (x not in left and y not in left) or e in banned:continue
  a,b=p._atoms_open[e]
  if cap[a]<=0 or cap[b]<=0:continue
  key=tuple(sorted(parts[x]+parts[y]+[e]))
  if key not in p._bridge_cache:
   p._bridge_cache[key]=solve(p,key,p._zeros)[0] is not None
  if p._bridge_cache[key]:
   left.discard(x);left.discard(y)
   if not left:break
 return [[i for i,f in enumerate(comp) if f==c] for c in sorted(left)]

def forest_open(s,v,floor,banned=(),audit=None):
 scores,z=v
 assert np.isfinite(scores).all()
 parent=list(range(s.n));sel={};cap=s.cap.copy()
 def find(x):
  while parent[x]!=x:x=parent[x]
  return x
 for e in np.argsort(-scores,kind='stable').tolist():
  if scores[e]<floor:break
  if e in banned:continue
  u,b=s.atoms[e].tolist();i,j=map(find,s.f[[u,b]].tolist())
  if i==j or min(cap[u],cap[b])<=0:continue
  candidate=assign(s,[*sel,e],z)
  if candidate is None:continue
  if len(sel)+1<s.n-1:
   blocked=open_components(s,candidate,banned)
   if blocked:
    if audit is not None:audit.append(dict(edge=e,closed=blocked,after=list(candidate)))
    continue
  sel=candidate;parent[i]=j;cap[u]-=1;cap[b]-=1
  if len(sel)==s.n-1:break
 check(s,sel)
 return sel
