from check_bridge import bridge
from probe import *
from review_io import *
from tree_decode import capacity
import networkx as nx
def dead(s,sel):
 # Exact test on fixed-edge components. Existing templates may all be reassigned.
 graph=nx.Graph();graph.add_nodes_from(range(s.n))
 ends=s.f[s.atoms].tolist()
 graph.add_edges_from(ends[e] for e in sel)
 comps=list(nx.connected_components(graph))
 feasible=set();capable=set();cross=set()
 z=[np.zeros(n) for n in s.count]
 own={f:i for i,cc in enumerate(comps) for f in cc}
 for e,(x,y) in enumerate(ends):
  i,j=own[x],own[y]
  if i==j:continue
  cross.update([i,j])
  if i in feasible and j in feasible:continue
  proposed=[*sel,e]
  if not capacity(s,proposed):continue
  capable.update([i,j])
  if bridge(s,proposed):feasible.update([i,j])
 out=[]
 for i,cc in enumerate(comps):
  sizes=sorted(int((s.f==f).sum()) for f in cc)
  out.append(dict(component=i,fragments=sorted(cc),fragment_atoms=sizes,closed=int(i not in feasible),reason='open' if i in feasible else 'pattern' if i in capable else 'capacity' if i in cross else 'no_domain'))
 return out
guardfiles();c.archive=PREV;setup('cpu',False);activate(BASELINE)
res=[]
for name in ['historical','new']:
 if name=='new':select_bank(BASELINE)
 for r in listed(O/'checks'/(name+'_scores.csv')):
  if int(r['complete']) and not int(r['connected']):
   sel=assess.signature(json.loads(r['output']))
   pieces=dead(sample(int(r['id'])),sel)
   res.append(dict(arm=r['arm'],id=r['id'],seed=r['seed'],closed=int(any(x['closed'] for x in pieces)),components=json.dumps(pieces)))
export(O/'checks/closure.csv',res)
