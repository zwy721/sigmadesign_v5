"""CPU-only paired analysis and unmodified raw molecule export. No model calls."""
from common_io import *
from pathway import *
from collections import Counter
import gzip
from contextlib import ExitStack
from functools import lru_cache
def graph_details(s,sel,ob):
 ix=torch.tensor([int(s.off[e])+v for e,v in sel.items()],dtype=torch.long)
 d,l,ca,cb=params(s,ix,ob.core_pos,ob.tips)
 info=[]
 for j,(e,v) in enumerate(sel.items()):
  a,b=s.atoms[e].tolist();fa,fb=s.f[[a,b]].tolist()
  x,y,t=s.l.options[e][v].tolist()
  assert t==1
  info.append(dict(edge=e,option=v,atom_a=a,atom_b=b,fragment_a=fa,fragment_b=fb,
                   port_a=x,port_b=y,local_port_a=x-s.l.candidate_offsets[fa],local_port_b=y-s.l.candidate_offsets[fb],
                   bond='SINGLE',length_A=float(d[j]),target_A=float(l[j]),error_A=float(abs(d[j]-l[j])),
                   cos_a=float(ca[j]),cos_b=float(cb[j]),evaluated_a=bool(s.rank[fa]>=2),evaluated_b=bool(s.rank[fb]>=2)))
 return info
def val(r,k):return int(r.get(k,0) or 0)
def pair(x,y,scope,index,metrics):
 ids=sorted(set(r['parent'] for r in x))
 assert [(z['parent'],z['id'],z['seed']) for z in x]==[(z['parent'],z['id'],z['seed']) for z in y]
 labels={p:i for i,p in enumerate(ids)}
 wins=np.array([[val(a,k)-val(b,k) for k in metrics] for a,b in zip(x,y)],dtype=float)
 pindex=np.array([labels[r['parent']] for r in x])
 counts=np.bincount(pindex)
 delta=np.zeros((len(ids),len(metrics)))
 np.add.at(delta,pindex,wins)
 rg=np.random.default_rng(81271)
 boot=rg.integers(0,len(ids),size=(10000,len(ids)))
 # Identical parent draws applied to all metrics and all available seeds.
 sampling=np.stack([np.bincount(row,minlength=len(ids)) for row in boot])
 estimates=(sampling@delta)/(sampling@counts)[:,None]
 lower,upper=np.quantile(estimates,[.025,.975],axis=0)
 for j,k in enumerate(metrics):
  yield dict(scope=scope,comparison=index,metric=k,parents=len(ids),n=len(x),left=sum(val(r,k) for r in x),right=sum(val(r,k) for r in y),
   gain=int((wins[:,j]>0).sum()),loss=int((wins[:,j]<0).sum()),unchanged=int((wins[:,j]==0).sum()),net=int(wins[:,j].sum()),
   parent_net_up=int((delta[:,j]>0).sum()),parent_net_down=int((delta[:,j]<0).sum()),pp=100*wins[:,j].mean(),lo95=100*lower[j],hi95=100*upper[j])

from tree_decode import check
def grp(r):return r['parent'],r['seed']
