from banklib import *
import core as c, native as nat,assess, networkx as nx
from functools import lru_cache
@lru_cache(None)
def sums(root):
 return {p:h for h,p in (s.split('  ',1) for s in (root/'SAMPLES.sha256').read_text().splitlines())}
def saved(root,p):
 assert sha(root/p)==sums(root)[str(p)]
 return pt(root/p)
def main():
 c.layouts=c.Layouts(pt(F/'bodies.pt'));c.refs=read(F/'adapted_refs.json');c.archive=P
 dev_ids,rows,seeds=dev()
 targets={(int(r['id']),int(r['seed']),r['arm']):int(r['hop2']) for r in listed(X/'checks/hops_by_endpoint.csv') if r['only_excluded']=='1' and r['arm'] in ('P_W1_TRIG','R_W2')}
 assert len(targets)==63
 masks={(r['body'],int(r['idx'])):r for r in listed(C/'mask.csv')}
 stats={(r['row_id'],r['order_id'],r['port']):r for r in listed(C/'rejected_orders.csv')}
 out=[];details=[]
 for r in listed(X/'PER_TRAJECTORY_RESULTS.csv'):
  i,sd,a=int(r['id']),int(r['seed']),r['report']
  if (i,sd,a) not in targets:continue
  assert i in dev_ids and sd in seeds
  arm=r['selected'];root=DEV if arm=='OLD18_TREE_OPEN' else X
  v=saved(root,Path('samples')/arm/f'{i}_{sd}.pt')
  s=c.sample(i);x=v['core_A']
  assert c.hash_t(v['T'],v['R'])==r['terminal']
  ob=c.pose(s,v['T'],v['R'],17);assert torch.equal(ob.core_pos,x)
  graph=nx.Graph()
  graph.add_edges_from((b.GetBeginAtomIdx(),b.GetEndAtomIdx()) for b in s.mol.GetBonds())
  cuts={tuple(pair):e for e in v['output'] for pair in [s.atoms[e].tolist()]}
  assert v['last'].keys()==v['output'].keys()
  graph.add_edges_from(cuts)
  h=nat.build(s,v['last'])
  tri={tuple(p) for p,t in zip(h.ends.tolist(),h.types.tolist()) if t==nat.EID('fragment_triangulation')}
  events=[]
  for k in (c.norm(x[s.ii]-x[s.jj])<1.6).nonzero().flatten().tolist():
   l,u=int(s.ii[k]),int(s.jj[k])
   if (l,u) in cuts:continue
   path=nx.shortest_path(graph,l,u);assert len(path)==3
   hub=path[1];cross=[j for j in [l,u] if tuple(sorted([hub,j])) in cuts]
   rec=dict(arm=a,id=i,parent=r['parent'],seed=sd,selected=arm,path=str(path),dist_A=float(c.norm(x[l]-x[u])),tri=int((l,u) in tri))
   for phase in ('last','output'):
    sel=v[phase]
    cos=[];flag=False;port=[]
    for j in cross:
     e=cuts[tuple(sorted([hub,j]))];side=s.atoms[e].tolist().index(hub)
     opt=sel[e];cand=int(s.l.options[e][opt,side]);f=int(s.f[hub]);idx=cand-s.l.candidate_offsets[f]
     bad=masks.get((s.keys[f],idx))
     flag|=bool(bad)
     angle=float(c.unit(ob.tips[cand]-x[hub])@c.unit(x[j]-x[hub]))
     peer=int(s.l.options[e][opt,1-side])
     peer_cos=float(c.unit(ob.tips[peer]-x[j])@c.unit(x[hub]-x[j]))
     cos.extend([angle,peer_cos])
     kp=stats[bad['row_id'],bad['order_id'],bad['port']] if bad else {}
     port.append(dict(key=s.keys[f],local=idx,masked=bool(bad),cos=angle,peer_cos=peer_cos,donor_13=kp.get('min_13_dist_donor'),mapped_13=kp.get('min_13_dist_mapped'),shift=kp.get('max_angle_shift_deg'),target_pair_A=float(c.norm(ob.tips[cand]-x[u if j==l else l]))))
    assert len(cross) in (1,2)
    if len(cross)==2:assert not rec['tri']
    rec[phase+'_ports']=json.dumps(port)
    rec[phase+'_min_cos']=min(cos);rec[phase+'_masked']=int(flag)
    rec[phase+'_class']=3 if len(cross)==2 else 1 if flag else 2 if min(cos)<.35 else 0
   details.append(rec);events.append(rec)
  assert len(events)==targets[i,sd,a]
  row=dict(arm=a,id=i,parent=r['parent'],seed=sd,selected=arm,hop2_pairs=len(events))
  for phase in ['last','output']:
   cats=[z[phase+'_class'] for z in events]
   row[phase+'_classes']=str(cats)
   row[phase+'_class']=next(j for j in (1,2,3,0) if j in cats)
  out.append(row)
 export(C/'hop2_taxonomy.csv',out);export(C/'hop2_pairs.csv',details)
 for arr in [out,details]:
  for phase in ('last','output'):print(len(arr),phase,Counter((r['arm'],r[phase+'_class']) for r in arr))
if __name__=='__main__':main()
