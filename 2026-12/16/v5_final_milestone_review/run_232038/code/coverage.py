from pathway import *
from tree_decode import domain,solve,capacity,forest_open
import sqlite3,networkx as nx
root=Path(os.environ['ROOT'])
c.archive=PREV;c.refs=readj(fix/'adapted_refs.json')
old=c.Layouts(saved(fix/'bodies.pt'));clean=c.Layouts(saved(root/'bodies_clean.pt'))
ds='test' if O.name=='official' else 'train'
db=sqlite3.connect((fix/'data'/ds/'official.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
out=[];recs=[];priorchecks=[]
activate(arms[0])
for i in proto['test']+proto['singles']:
 r=rows[i];record=db.execute('select record from examples where id=?',(int(r['complex']),)).fetchone()[0]
 if 'source_sha' in r:assert side(record)==r['source_sha']
 item=json.loads(record)
 meta=dict(panel=O.name,id=i,parent=r['parent'],N=int(r['N']),unreachable=len(item['targets'].get('unreachable',[])),body_support=1)
 bonds=item['targets']['bonds'];refs=[]
 for name,l in [('old',old),('M2',clean)]:
  c.layouts=l;sample.cache_clear();s=sample(i);prob=domain(s)
  assert list(s.keys)==[v['body'] for v in item['inputs']['fragments']]
  if name=='old':
   assert len(s.atoms)==int(r['pairs']) and len(s.opt)==int(r['options'])
   m={p:e for e,p in prob.ends.items()}
   for b in bonds:
    ex=tuple(map(tuple,b['ends']))
    refs.append((tuple(s.atoms[m[ex]].tolist()) if ex in m else None,b))
   orig=set(map(tuple,s.atoms.tolist()))
  else:
   for sd in proto['seeds']:
    T,R=prior(i,sd,False)
    priorchecks.append(dict(id=i,seed=sd,hash=hash_t(T,R),sha256=proto['priors'][pkey(i,sd)+'.pt']))
  ix={tuple(x):e for e,x in enumerate(s.atoms.tolist())}
  graph=nx.Graph();graph.add_nodes_from(range(s.n))
  valid=[e for e in range(len(s.atoms)) if capacity(s,[e])]
  graph.add_edges_from(s.f[s.atoms[valid]].tolist())
  weights={};missing=[]
  for j,(atoms,b) in enumerate(refs):
   if atoms not in ix:missing.append(j);continue
   e=ix[atoms];f=prob.ends[e][0][0]
   codes=s.l.bodies[f]['codes'].numpy()[prob.options[e][:,0]]
   mask=(codes==[b['bond'],*b['condition']]).all(1)
   if not mask.any():missing.append(j)
   weights[e]=np.where(mask,0.,-np.inf)
  ok=not missing and len(weights)==s.n-1 and solve(prob,weights,weights)[0] is not None
  witness=bool(ok and capacity(s,weights))
  if not witness:
   zeros=[np.zeros(n) for n in s.count]
   for trial in range(5):
    priority=np.random.default_rng(trial).random(len(zeros))
    if trial==0:priority[list(weights)]+=2
    if len(forest_open(s,(priority,zeros),-1))==s.n-1:witness=True;break
  meta.update({name+'_'+k:v for k,v in dict(pairs=len(ix),options=len(s.opt),legal_pairs=len(valid),connected_domain=int(nx.is_connected(graph)),tree_witness=int(witness),reference_joint=int(ok),missing=str(missing),sites=len(s.l.ends),active_bodies=int(all(len(z['tip']) for z in s.l.bodies) or s.n==1)).items()})
 meta.update(lost_edges=len(orig-set(ix)),added_edges=len(set(ix)-orig),keys=json.dumps(s.keys))
 out.append(meta)
export(O/'checks/coverage.csv',out);export(O/'checks/prior.csv',priorchecks)
info={k:sum(v[k] for v in out) for k in out[0] if k not in ['keys','parent','N','panel','id'] and isinstance(out[0][k],int)}
info.update(n=len(out),prior_count=len(priorchecks),lost_domain=[r['id'] for r in out if r['lost_edges']],joint_lost=[r['id'] for r in out if r['old_reference_joint'] and not r['M2_reference_joint']],no_witness=[r['id'] for r in out if not r['M2_tree_witness']])
print(info);dump(O/'checks/coverage.json',info)
