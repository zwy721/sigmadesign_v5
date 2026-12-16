"""Read-only cross-check: independent BFS for each fragment cut, including mono bridges."""
from probe import *
from dual import field
import networkx as nx
guardfiles();c.archive=PREV;activate('R_ZERO');setup('cpu',False)
report=[]
for i in proto['first32']+proto['next96']:
 s=sample(i)
 for a in [REF,NEW]:
  rec,v=linked(a,i,14317)
  if not v:continue
  h=build(s,v['output'])
  graph=nx.Graph();graph.add_nodes_from(range(len(s.f)))
  graph.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in s.mol.GetBonds())
  graph.add_edges_from(s.atoms[e].tolist() for e in v['output'])
  paths=dict(nx.all_pairs_shortest_path(graph,cutoff=3))
  pairs=list(zip(s.ii.tolist(),s.jj.tolist()))
  assert set(pairs)=={(x,y) for x,f in enumerate(s.f.tolist()) for y,g in enumerate(s.f.tolist()) if x<y and f!=g}
  # Check each archived input before the independent synthetic chain below.
  rep,f,r,hops=field(s,h,v['T'],v['R'],.75,.98)
  short=mono=three=0
  for j,(x,y) in enumerate(pairs):
   path=paths[x].get(y)
   n=len(path)-1 if path else 4
   assert n==min(4,int(hops[j]))
   if n<=2:
    assert f[j].count_nonzero()==0
    short+=1
    if n==2 and len({int(s.f[u]) for u in path})==3 and int((s.f==s.f[path[1]]).sum())==1:mono+=1
   elif n==3:three+=1
  assert not rep[h.m:].count_nonzero() and norm(rep.sum(0))<.0001
  report.append(dict(id=i,arm=a,seed=14317,pairs=len(pairs),excluded=short,single_atom_hop2=mono,hop3=three,dummy=len(h.dummy),virtual=len(h.q)-h.m-len(h.dummy)))
assert sum(r['single_atom_hop2'] for r in report)>0
# A synthetic chain of four distinct one-atom bodies, all positions exactly coincident.
s=SimpleNamespace(f=torch.arange(4),mol=Chem.MolFromSmiles('C.C.C.C'),l=SimpleNamespace(q=torch.zeros(4,3)),atoms=torch.tensor([[0,1],[1,2],[2,3]]))
s.ii,s.jj=torch.triu_indices(4,4,1)
h=SimpleNamespace(sel={0:0,1:0,2:0},valid=torch.ones(4,dtype=torch.bool),m=4,f=s.f,q=s.l.q)
rep,f,r,hops=field(s,h,s.l.q,torch.eye(3).repeat(4,1,1),.5,.8)
assert (rep==torch.tensor([[.8,0,0],[0,0,0],[0,0,0],[-.8,0,0]])).all()
export(O/'checks/hop_test.csv',report)
result=dict(ok=True,graphs=len(report),zero_overlap_chain=True,**{k:sum(r[k] for r in report) for k in ['pairs','excluded','single_atom_hop2','hop3','dummy','virtual']})
dump(O/'checks/topology.json',result)
print(result)
