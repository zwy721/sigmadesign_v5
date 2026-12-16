from banklib import *
from itertools import combinations
b=bank()
rows=[]
for r in listed(C/'library_audit.csv'):
 if not r['min_13_angle_mapped'] or float(r['min_13_angle_mapped'])>=80 or float(r['max_angle_shift_deg'])<=10:continue
 key=r['body'];j=int(r['row_id']);core=b.library.cores[j];m=b.molecules[j]
 order=np.array(r['order'].split(),int);q=b.library.cores[b.groups[key][0]].xyz.double().numpy()
 s=core.xyz.double().numpy();rot=alignment(s[order][None],q[None])[0]
 port=next(p for p in core.ports if p.key==r['port']);a=port.anchor
 tip=np.asarray(port.dummy)-s[a];w=q[np.argsort(order)]
 ns=[v.GetIdx() for v in m.GetAtomWithIdx(a).GetNeighbors()]
 def vol(x,i,k,v):
  mat=np.stack([x[i]-x[a],x[k]-x[a],v])
  return np.linalg.det(mat/np.linalg.norm(mat,axis=1,keepdims=True))
 pairs=[(vol(s,i,k,tip),vol(w,i,k,tip@rot)) for i,k in combinations(ns,2)]
 rows.append(dict(**r,vol=str(pairs),invert=any(x*y<0 for x,y in pairs),degree=len(ns),orders=len(atom_orders(m,b.reference_mol(key)))))
export(C/'handedness.csv',rows)
for r in rows:
 if r['body']=='19/C[C@@H]1CNCCN1' or (r['orders']==1 and r['skeleton']=='CCCCOOO' and float(r['min_13_dist_mapped'])>=1.75):
  print(r['row_id'],r['min_13_angle_mapped'],r['min_13_dist_mapped'],r['vol'])
