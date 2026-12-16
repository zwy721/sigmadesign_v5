from native import *
from logit_d import Problem
from tree_dp import solve,groups
def domain(s):
 if hasattr(s,'treeproblem'):return s.treeproblem
 ends={e:(s.l.ends[x],s.l.ends[y]) for e,(x,y) in enumerate(s.l.pairs.tolist())}
 opts={e:s.l.options[e][:,:2].numpy()-[s.l.candidate_offsets[f] for f,j in pair] for e,pair in ends.items()}
 pats={i:[frozenset(int(v) for v in row) for row in b['patterns']] for i,b in enumerate(s.l.bodies)}
 sites={i:np.repeat(np.arange(len(b['site'])),np.diff(b['offsets'])).tolist() for i,b in enumerate(s.l.bodies)}
 s.treeproblem=Problem([],{},ends,opts,{},pats,sites)
 return s.treeproblem
def capacity(s,edges):
 return all(n<=s.cap[a] for a,n in Counter(v for e in edges for v in s.atoms[e].tolist()).items())
def check(s,sel,cyclic=False):
 p=domain(s)
 if not cyclic:assert len(sel)<=s.n-1 and not groups(p,sel)[1]
 occupancy(p,sel);options(s,sel)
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
