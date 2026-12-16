from banklib import *
def angles(v,w):
 return np.degrees(np.arccos(np.clip((v*w).sum(-1)/np.maximum(1e-15,np.linalg.norm(v,axis=-1)*np.linalg.norm(w,axis=-1)),-1,1)))
def scan():
 b=bank()
 for key,ids in b.groups.items():
  q=b.library.cores[ids[0]].xyz.double().numpy();ref=b.reference_mol(key)
  formula=''.join(sorted(a.GetSymbol() for a in ref.GetAtoms()))
  sv=np.linalg.svd(q,compute_uv=False);rank=int((sv>max(.035,sv[0]*.01)).sum())
  for row_id in ids:
   core=b.library.cores[row_id];src=core.xyz.double().numpy()
   m=b.molecules[row_id];orders=atom_orders(m,ref)
   target=src[orders];rot=alignment(target,np.broadcast_to(q,target.shape))
   rms=np.sqrt(((target@rot-q)**2).sum(2).mean(1))
   u,d,v=np.linalg.svd(target.transpose(0,2,1)@q)
   det=np.linalg.det(u@v)
   parity=np.where((d[:,-1]<1e-8)|(rank<3),'degenerate',np.where(det<0,'reflection','proper'))
   inv=np.argsort(orders,axis=1)
   for i,o in enumerate(orders):
    common=dict(body=key,skeleton=formula,row_id=row_id,order=' '.join(map(str,o)),order_id=i,rank=rank,orthogonal_det=round(det[i]),orientation=parity[i],core_RMSD=rms[i],min_rmsd=rms.min(),delta_rmsd=rms[i]-rms.min())
    if not core.ports:yield common
    for port in core.ports:
     a=port.anchor;idx=inv[i,a];anchor=m.GetAtomWithIdx(a)
     ns=[x.GetIdx() for x in anchor.GetNeighbors()]
     dv=np.asarray(port.dummy)-src[a];mv=dv@rot[i]
     p=dict(**common,port=port.key,anchor=idx,small_ring=int(anchor.IsInRingSize(3)),partners=len(port.accepts))
     if ns:
      dw=src[ns]-src[a];mw=q[inv[i,ns]]-q[idx];ad=angles(dv,dw);am=angles(mv,mw)
      p.update(min_13_dist_mapped=np.linalg.norm(mw-mv,axis=1).min(),min_13_angle_mapped=am.min(),
       min_13_dist_donor=np.linalg.norm(dw-dv,axis=1).min(),min_13_angle_donor=ad.min(),max_angle_shift_deg=abs(ad-am).max())
     yield p
if __name__=='__main__':
 data=list(scan());print('rows',len(data));export(C/'library_audit.csv',data)
