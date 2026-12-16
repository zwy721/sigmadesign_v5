"""Independent veto and resampling checks on existing dev shards only."""
from records import *
from tree_dp import solve
from collections import defaultdict
c.archive=PREV;setup('cpu',False);activate(NEW);guardfiles()
witness=[];warn=[];unaffected=0;unchanged=Counter()
for i,sd in tasks():
 s=sample(i);p=domain(s);z=zeros(s)
 a,x=record(NEW,i,sd);b,y=record(BASE,i,sd)
 assert a['row']['init']==b['row']['init']
 if a['row']['blocked']==0:
  unaffected+=1;unchanged['output']+=x['output']==y['output'];unchanged['terminal']+=int(a['row']['terminal']==b['row']['terminal'])
 for st in a['steps']:
  if st['warnings']:
   warn.append(dict(id=i,seed=sd,k=st['k'],warnings=st['warnings'],**{key:st[key] for key in st['warnings']}))
 for item in a['audit']:
  for trial in item['reject']:
   E=trial['after'];g=nx.Graph();g.add_nodes_from(range(s.n));g.add_edges_from(s.f[s.atoms[e]].tolist() for e in E)
   assert nx.is_forest(g) and len(E)<s.n-1 and assign(s,E,z) is not None
   cert=[]
   for C in trial['closed']:
    assert set(C)==nx.node_connected_component(g,C[0])
    tried=0
    for j,(u,v) in enumerate(s.f[s.atoms].tolist()):
     if j in item['banned'] or (u in C)==(v in C):continue
     edges=E+[j]
     if capacity(s,edges):
      tried+=1;assert solve(p,edges,z)[0] is None
    cert.append(tried)
   witness.append(dict(id=i,seed=sd,k=item['k'],edge=trial['edge'],closed=trial['closed'],joint_checks=cert))
export(O/'checks/veto_proofs.csv',witness);export(O/'checks/warnings.csv',warn)
pairs=[r for r in listed(O/'PAIRED.csv') if r['scope']=='all']
allrows=listed(O/'PER_TRAJECTORY_RESULTS.csv');assert len(allrows)==2304
keys=sorted({int(r['parent']) for r in allrows});draws=np.random.default_rng(81271).integers(0,128,(10000,128))
assert len(keys)==128
for r in pairs:
 l,h=r['comparison'].split(' - ');v=defaultdict(int)
 for t in allrows:
  if t['arm'] in (l,h):v[int(t['parent'])]+=int(t[r['metric']])*(1 if t['arm']==l else -1)
 d=np.array([v[p] for p in keys])
 assert abs(100*d.sum()/384-float(r['pp']))<1e-8
 assert np.allclose(np.quantile(d[draws].sum(axis=1)*100/384,[.025,.975]),[float(r['lo95']),float(r['hi95'])])
dump(O/'checks/recheck.json',dict(verified_vetoes=len(witness),paired_metrics=len(pairs),no_veto=unaffected,no_veto_identical=unchanged))
print(len(witness),len(pairs),unaffected,unchanged,warn)
