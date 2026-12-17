"""Extra channel is in native pseudo-force units, before mass and inertia."""
from core import *
from native import rigid, NID
import assess
from common_io import *
protocol=readj(O/'PROTOCOL.json')
limits=protocol['caps']
def graph_hops(s,h):
 if not hasattr(h,'hops'):
  whole=assess.compose(s,h.sel,s.l.q)
  assert whole.GetNumAtoms()==len(s.f)==h.m and h.valid[:h.m].all()
  # RDKit returns a large sentinel for disconnected atoms, hence the >=4 class.
  d=Chem.GetDistanceMatrix(whole,useBO=False,force=True)
  h.hops=torch.tensor(d[s.ii.numpy(),s.jj.numpy()],dtype=torch.float32)
  assert int((h.hops==1).sum())==len(h.sel)
 return h.hops

def field(s,h,T,R,alpha,cap):
 x=rigid(h.q,h.f,T,R)[:h.m]
 hops=graph_hops(s,h)
 delta=x[s.ii]-x[s.jj]
 r=norm(delta)
 direction=delta/r.clamp_min(1e-4)[:,None]
 close=(r<.05)&(hops>=3)
 if close.any():
  diff=T[s.f[s.ii[close]]]-T[s.f[s.jj[close]]]
  diff[norm(diff)<1.e-6]=torch.tensor([1.,0.,0.])
  direction[close]=unit(diff)
 cut=torch.where(hops==3,2.2,2.6)
 mag=((cut-r).clamp_min(0)*alpha).clamp_max(cap)
 mag[hops<=2]=0
 f=direction*mag[:,None]
 assert not f[hops<=2].count_nonzero() and torch.isfinite(f).all()
 out=torch.zeros_like(h.q)
 out.index_add_(0,s.ii,f);out.index_add_(0,s.jj,-f)
 assert not out[h.m:].count_nonzero()
 return out,f,r,hops

def combine(states,k,b,idx,flat,force,T,R,shift,P,mass,I,t,dt,baseline,d):
 factors=[];vectors=[];indexes=[];offset=0;parts=[];masses=[]
 for q in states:
  s=sample(q.i);h=q.h
  parts.append(s.n);masses.append(int(h.mass.sum()))
  assert h.valid[:h.m].all()
  indexes.append(torch.where(h.valid)[0]+h.offset+offset)
  offset+=h.offset+len(h.f)
  coeff=q.gain if protocol['grids'][q.arm]['time'][k]<=.35 else 0.
  q.rep=dict(alpha=coeff,pairs_active=0,hop3_active=0,near_zero=0,factor=1.,dT_bound_A=0.,dR_bound_rad=0.,rep_max=0.,rep_rms=0.)
  if coeff:
   rep,f,r,hops=field(s,h,q.T,q.R,coeff,q.cap)
   active=f.square().sum(1)>0
   q.rep.update(pairs_active=int(active.sum()),hop3_active=int((active&(hops==3)).sum()),near_zero=int(((r<.05)&active).sum()))
  else:rep=torch.zeros_like(h.q)
  vectors.append(rep[h.valid])
 assert torch.equal(torch.cat(indexes),idx.cpu())
 assert len(force)==sum(masses) and force.dtype==torch.float32 and not d.reverse_rotations
 native=force.detach().cpu().split(masses)
 for q,n in zip(states,native):
  real=n[:q.h.m];q.rep['native_rms']=float(norm(real).square().mean().sqrt())
  if getattr(q,'capture_force',False):q.measured=norm(real)
 if not any(q.rep['pairs_active'] for q in states):return baseline
 # Global scale per molecule preserves pair antisymmetry. Reduce ONLY extra force
 # if the induced native tangent bound is too high. Never alter coordinates or noise.
 factors=np.ones(len(states))
 tc=d.diffuser._r3_diffuser.diffusion_coef(t.view(-1)).square()*dt*SCALE
 rc=d.diffuser._so3_diffuser.diffusion_coef(t.view(-1)).square()*dt/(2**.5)
 for attempt in range(14):
  extra=torch.cat([vec*float(a) for vec,a in zip(vectors,factors)]).to(force.device)
  ff,tor=d.linear_mechanics(b.pos_t[idx],force+extra,flat[idx],T)
  tor=tor-(P@tor.unsqueeze(-1)).squeeze(-1)
  update=d._predict_fragment_updates(ff,tor,mass,I)
  combined=d._compute_scores(dict(T_t=T,R_t=R),update,t.expand(len(T)))
  da=norm((combined['pred_R_score']-baseline['pred_R_score']).flatten(1))*rc
  dx=norm(combined['pred_T_score']-baseline['pred_T_score'])*tc+norm(shift)*SCALE*da
  bounds=torch.stack([dx,da],1).cpu().split(parts)
  mx=np.array([z.amax(0).numpy() for z in bounds])
  assert np.isfinite(mx).all()
  ratio=(mx/[limits['translation_A'],limits['rotation_rad']]).max(axis=1)
  bad=ratio>1.
  if not bad.any():break
  factors[bad]*=np.minimum(.7,.9/ratio[bad])
 else:raise FloatingPointError('force-only limit unresolved')
 for j,(q,v) in enumerate(zip(states,vectors)):
  a=float(factors[j]);n=norm(v[:q.h.m])*a
  q.rep.update(factor=a,dT_bound_A=float(mx[j,0]),dR_bound_rad=float(mx[j,1]),rep_max=float(n.max()),rep_rms=float(n.square().mean().sqrt()))
 return combined

