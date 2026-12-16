from banklib import *
import sqlite3,base64
from sigmadesign5.connection_input import Layouts
from tree_decode import domain,solve
def main():
 ids,rows,seeds=dev()
 old=pt(F/'bodies.pt');new=pt(O/'bodies_clean.pt');mask=read(O/'mask.json')
 oldL,newL=map(Layouts,(old,new))
 frames=sqlite3.connect((F/'frames.sqlite').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
 gids={int(r['parent']) for r in rows.values()}
 plans={d['graph']:d for d in map(json.loads,gzip.open(F/'plans.jsonl.gz')) if d['graph'] in gids}
 refs=read(F/'adapted_refs.json')
 edges=read(Path('experiments/2026-12/15/fixed_graph_redenoise/run_214725/checks/reference_endpoints.json'))
 results=[];summary=[];problems=[]
 for i in ids:
  row=rows[i];parent=int(row['parent']);ix=int(row['complex'])
  data=pt(P/'labels'/f'{i}.pt');parts=data['fragments']
  keys=tuple(p['body'] for p in parts)
  xyz=np.frombuffer(frames.execute('select xyz from frames where id=?',(ix,)).fetchone()[0],dtype='<f8').reshape(-1,3)
  plan=plans[parent]
  owner={}
  for part,slot in zip(parts,plan['slots'],strict=True):
   assert slot['key']==part['body']
   atoms=slot['atoms']
   perm,R0,T0=fit_core(old[slot['key']]['q'].double().numpy(),xyz[atoms],np.asarray(slot['orders']))
   assert np.allclose(part['R0'],R0) and np.allclose(part['T0'],T0)
   owner.update({atoms[a]:j for j,a in enumerate(perm)})
  offsets=np.cumsum([0]+[len(old[k]['q']) for k in keys])
  caps=[a.GetTotalNumHs() for k in keys for a in Chem.Mol(bytes.fromhex(refs[k])).GetAtoms()]
  truth=[e for e in plan['edges'] if e[4]=='SINGLE']
  used=Counter(v for a,b,t in edges[str(i)] for v in (a,b))
  capbad=[u for u,num in used.items() if num>caps[u]]
  out=[dict(id=i,parent=parent,edge=j,capacity_pass=int(not capbad)) for j in range(len(truth))]
  info=dict(id=i,parent=parent,n_edges=len(truth),capacity_blocked_atoms=str(capbad),capacity_pass=int(not capbad))
  for name,layouts in [('old',oldL),('M1',oldL),('M2',newL)]:
   l=layouts.get(keys);atoms=l.site_atom[l.pairs];s=SimpleNamespace(l=l)
   prob=domain(s);scores={};nlegal=0
   index={tuple(x):e for e,x in enumerate(atoms.tolist())}
   for j,(edge,label) in enumerate(zip(truth,data['targets']['bonds'],strict=True)):
    f,g,u,v,bond,x,y=edge
    a,b=owner[u],owner[v]
    pair=int(offsets[f]+a),int(offsets[g]+b)
    assert [*pair,bond] in edges[str(i)]
    assert label['condition']==[x,y] and label['valid']
    rr=out[j];rr.update(atom_a=pair[0],atom_b=pair[1],key_a=keys[f],key_b=keys[g],condition=str([x,y]))
    e=index.get(pair)
    rr[name+'_legal']=0
    if e is None:rr[name+'_reason']='site or edge absent';continue
    opt=prob.options[e];A,B=l.bodies[f],l.bodies[g]
    good=(A['codes'].numpy()[opt[:,0],1:]==[x,y]).all(1)
    if name=='M1':
     for z,k in enumerate([keys[f],keys[g]]):good&=~np.isin(opt[:,z],mask[k])
    scores[e]=np.where(good,0.,-np.inf)
    if not good.any():rr[name+'_reason']='no matching chemistry';continue
    nlegal+=1;rr[name+'_legal']=1
    ds=[]
    for z,(h,w) in enumerate([(f,v),(g,u)]):
     po=parts[h];local=(xyz[w]-po['T0'])@np.array(po['R0'])
     ds.append(label_distance(l.bodies[h],l.ends[int(l.pairs[e,z])][1],opt[good,z],local))
     rr[name+'_min_'+str(z)]=float(ds[-1].min())
    cost=np.sqrt((ds[0]**2+ds[1]**2)/2)
    if name=='old':
     stored=label['cost']
     if isinstance(stored,str):stored=np.frombuffer(base64.b64decode(stored),dtype='<f8')
     if isinstance(stored,bytes):stored=np.frombuffer(stored,dtype='<f8')
     assert np.allclose(stored,cost,atol=1e-8)
    rr[name+'_min_joint']=float(cost.min())
   feasible=nlegal==len(truth) and solve(prob,scores,scores)[0] is not None
   info[name+'_feasible']=int(feasible);info[name+'_legal']=nlegal
   for rr in out:rr[name+'_patterns']=int(feasible)
  for rr in out:
   why=[]
   for name in ['M1','M2']:
    if not rr[name+'_legal']:why.append(name+' '+rr[name+'_reason']);continue
    if not rr[name+'_patterns']:why.append(name+' joint patterns incompatible')
    for field in ['min_0','min_1','min_joint']:
     delta=rr[name+'_'+field]-rr['old_'+field]
     rr[name+'_delta_'+field]=delta
     if delta>1e-8:why.append(f'{name} {field} +{delta:.7g} A (old representative filtered or reclustered)')
   rr['reason']=' | '.join(why)
   if why:print(i,rr['edge'],rr['key_a'],rr['key_b'],rr['reason']);problems.append(rr)
  summary.append(info);results+=out
 export(C/'ref_compatibility.csv',results);export(C/'parents.csv',summary)
 write(C/'reference_issues.json',problems)
 print('summary',len(summary),len(results),{name:sum(x[name] for x in summary) for name in ['old_feasible','M1_feasible','M2_feasible','old_legal','M1_legal','M2_legal','capacity_pass']})
if __name__=='__main__':main()
