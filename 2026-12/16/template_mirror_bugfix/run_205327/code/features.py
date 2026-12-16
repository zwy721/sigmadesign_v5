"""CPU-only audit of the two bank-dependent C0 features at identical prior poses."""
from probe import *
def views(arm):
 select_bank(arm);activate(arm)
 for i in proto['first32']+proto['next96']:
  s=sample(i)
  site=s.l.site_atom;cs=s.l.candidate_site
  count=cs.bincount(minlength=len(site)).float().log1p()
  assert len(set(site.tolist()))==len(site)
  for sd in proto['seeds']:
   T,R=prior(i,sd,False);ob=pose(s,T,R,0);pos=ob.core_pos[site]
   ds=torch.cdist(ob.tips,pos,compute_mode='donot_use_mm_for_euclid_dist')
   res=pos.new_full((len(site),len(site)),torch.inf)
   res.scatter_reduce_(0,cs[:,None].expand(-1,len(site)),ds,reduce='amin')
   yield (i,sd),(hash_t(ob.core_pos),site.tolist(),count,res,set(map(tuple,s.atoms.tolist())))
if __name__=='__main__':
 guardfiles();c.archive=PREV;setup('cpu',False)
 baseline=dict(views('M1_MAIN'));output=[]
 for (i,sd),(h,sites,count,res,edges) in views('M2_MAIN'):
  old,atoms,orig,x,pairs=baseline[i,sd]
  assert h==old
  common=sorted(set(atoms)&set(sites))
  a=[atoms.index(k) for k in common];b=[sites.index(k) for k in common]
  delta=(res[b][:,b]-x[a][:,a]).abs()
  assert torch.isfinite(delta).all()
  output.append(dict(id=i,parent=rows[i]['parent'],seed=sd,prior_xyz=h,sites_old=len(atoms),sites_new=len(sites),common=len(a),
   count_changed=int((orig[a]!=count[b]).sum()),residual_total=delta.numel(),residual_changed=int((delta>0).sum()),mean_abs_A=float(delta.mean()),max_abs_A=float(delta.max()),
   edge_domain_removed=len(pairs-edges),edge_domain_added=len(edges-pairs)))
 assert len(output)==384
 export(O/'checks/layout_delta.csv',output)
 for k in ['count_changed','residual_changed','edge_domain_removed','edge_domain_added']:
  print(k,sum(int(r[k]>0) for r in output),sum(r[k] for r in output))
