from core import *
from sigmadesign5.evaluation import graph_recovered
rdBase.DisableLog('rdApp.error')
audit=base/'14/independent_system_audit'
def signature(sel):return {int(e):int(k) for e,k in sel.items()}
def final(s,r):
 score=r['diff'].numpy()
 z=[x.numpy() for x in r['z'].split(s.count)] if len(score) else []
 if not np.isfinite(score).all() or not np.isfinite(r['z'].numpy()).all():raise ValueError('nonfinite logits')
 p=problem(s.l,score,z)
 assert p.order==sorted(np.flatnonzero(score>=0).tolist(),key=lambda i:-score[i])
 sel,ev=decode(p,pol);occupancy(p,sel)
 return signature(sel),int(sum(x['limited'] for x in ev)),len(p.order)
def compose(s,sel,x):
 mol=Chem.RWMol(s.mol)
 for e in sel:
  a,b=s.atoms[e].tolist()
  for j in (a,b):
   atom=mol.GetAtomWithIdx(j)
   if atom.GetNumExplicitHs():atom.SetNumExplicitHs(atom.GetNumExplicitHs()-1)
  mol.AddBond(a,b,Chem.BondType.SINGLE)
 conf=Chem.Conformer(len(x))
 for j,xyz in enumerate(x.tolist()):conf.SetAtomPosition(j,xyz)
 mol.AddConformer(conf)
 return mol
def quality(s,T,R,sel,ob):
 x,y=ob.core_pos,ob.tips
 mol=compose(s,sel,x)
 counts=Counter(atom for e in sel for atom in s.atoms[e].tolist())
 excess=sum(max(0,v-int(s.cap[j])) for j,v in counts.items())
 # Sanitization never drops an invalid component or adds a missing bond.
 status=str(Chem.SanitizeMol(mol,catchErrors=True))
 components=len(Chem.GetMolFrags(mol))
 valid=int(status=='SANITIZE_NONE' and not excess and mol.GetNumAtoms()==len(x))
 connected=int(components==1)
 cross=norm(x[s.ii]-x[s.jj])
 adj=torch.zeros(len(x),len(x),dtype=torch.bool)
 if sel:
  idx=torch.tensor([int(s.off[e])+k for e,k in sel.items()])
  dist,target,ca,cb=params(s,idx,x,y)
  a,b=s.atoms[list(sel)].T;adj[a,b]=adj[b,a]=True
  err=(dist-target).abs()
  ab=(ca<.35)&(s.rank[s.f[a]]>=2)
  ba=(cb<.35)&(s.rank[s.f[b]]>=2)
  bad_direction=int((ab|ba).sum())
 else:
  bad_direction=0;dist=err=target=torch.empty(0)
 short=int((dist<1.10).sum());long=int((dist>2.).sum())
 bad_len=int(((dist<1.10)|(dist>2.)|(err>.35)).sum())
 nonbond=cross[~adj[s.ii,s.jj]]
 c1=int((nonbond<1.60).sum());c0=int((cross<1.10).sum())
 prot=norm(x[:,None]-s.p[None]);c2=int((prot<1.50).sum())
 collision=int(not (c0 or c1 or c2))
 radial=norm(T*SCALE-s.center)
 near=torch.stack([prot[s.f==i].min() for i in range(s.n)])
 escaped=int(((radial>s.radius+1)|(near>5)).sum())
 det=(torch.linalg.det(R)-1).abs().max()
 ortho=(R.mT@R-torch.eye(3)).abs().max()
 rigid=int(det<1e-3 and ortho<1e-3 and torch.isfinite(x).all())
 geo=int(rigid and not (bad_len or bad_direction))
 joint=int(valid and connected and geo and collision and not escaped)
 return dict(success=joint,valid=valid,sanitize=status,excess=excess,connected=connected,components=components,geometry=geo,rigid=rigid,short=short,long=long,
   bad_length=bad_len,bad_direction=bad_direction,pred_min=float(dist.min()) if len(dist) else None,pred_max=float(dist.max()) if len(dist) else None,
   pred_MAE=float(err.mean()) if len(err) else None,bond_lengths_A=json.dumps([round(float(z),4) for z in dist]),
   collision_ok=collision,hard_overlaps=c0,nonbond_clashes=c1,pocket_clashes=c2,min_nonbond_A=float(nonbond.min()) if len(nonbond) else None,
   min_pocket_A=float(prot.min()),region_ok=int(not escaped),escaped=escaped,wall_radius_A=s.radius,max_radius_A=float(radial.max()),max_nearest_pocket_A=float(near.max()),
   det_error=float(det),ortho_error=float(ortho))
@lru_cache(6)
def reference(i):
 v=load(audit/'layouts'/f'{i}.pt')
 return v['keys'],{(min(a,b),max(a,b)):z for a,b,z in v['links']}
def compare(s,sel,q):
 keys,ref=reference(s.i);assert tuple(keys)==s.keys
 pred={tuple(s.atoms[e].tolist()):'SINGLE' for e in sel}
 true=set(ref);est=set(pred);tp=len(true&est);typed=sum(ref[e]==pred[e] for e in true&est)
 # Expand sites to all physical atoms so unreachable positives remain in the denominator.
 l=SimpleNamespace(bodies=[dict(key=b['key'],site=torch.arange(len(b['q'])),permutations=b['permutations']) for b in s.l.bodies],
  ends=[(i,a) for i,b in enumerate(s.l.bodies) for a in range(len(b['q']))])
 def code(p,typed):return {(u,v,t if typed else 1) for (u,v),t in p.items()}
 sym=graph_recovered(l,code(ref,False),code(pred,False))
 exact=graph_recovered(l,code(ref,True),code(pred,True))
 return dict(truth=len(ref),pred=len(pred),tp=tp,fp=len(pred)-tp,fn=len(ref)-tp,correct_type=typed,precision=tp/len(pred) if pred else None,recall=tp/len(ref) if ref else None,
  edge_F1=2*tp/(len(ref)+len(pred)) if (ref or pred) else None,type_acc=typed/tp if tp else None,exact_index=int(pred==ref),exact_sym=int(exact),connectivity_exact_sym=int(sym),
  novel_valid_connected=int(q['valid'] and q['connected'] and not sym),novel_success=int(q['success'] and not sym),reference_success=int(q['success'] and exact))
