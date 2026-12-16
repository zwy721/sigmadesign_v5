"""Independent raw-geometry event identities and transitions at fixed endpoint IDs."""
from analyze import *
from collections import defaultdict
from rdkit import Chem
from types import SimpleNamespace as NS

def get_events(s,arm,sd):
 rec,z=linked(arm,s.i,sd)
 if not z:return None
 r=rec['row'];sel=z['output']
 ob=pose(s,z['T'],z['R'],17)
 x=ob.core_pos; assert torch.equal(x,z['core_A'])
 hop=Chem.GetDistanceMatrix(assess.compose(s,sel,x),useBO=False,force=True)
 a,b=s.ii,s.jj
 h=torch.tensor(hop[a.numpy(),b.numpy()])
 cross=norm(x[a]-x[b])
 def items(mask):return set(zip(a[mask].tolist(),b[mask].tolist()))
 ev=dict(pocket_clashes=set(map(tuple,torch.nonzero(norm(x[:,None]-s.p[None])<1.5).tolist())),
         nonbond_clashes=items((h>1)&(cross<1.6)),hard_overlaps=items(cross<1.10))
 edges=list(sel)
 if edges:
  ids=torch.tensor([int(s.off[e])+sel[e] for e in edges])
  d,t,u,v=params(s,ids,x,ob.tips)
  left,right=s.atoms[edges].T
  length=(d<1.10)|(d>2.)|((d-t).abs()>.35)
  direct=((u<.35)&(s.rank[s.f[left]]>=2))|((v<.35)&(s.rank[s.f[right]]>=2))
  for key,mask in [('bad_length',length),('bad_direction',direct)]:ev[key]={e for e,flag in zip(edges,mask) if flag}
 else:ev.update(bad_length=set(),bad_direction=set())
 for k in counts:assert len(ev[k])==r[k],(s.i,sd,arm,k,len(ev[k]),r[k])
 cl=ev['nonbond_clashes']
 return NS(ev=ev,sel=sel,r=r,z=z,ob=ob,hop2=sum(hop[a,b]==2 for a,b in cl),hop3=sum(hop[a,b]==3 for a,b in cl),
           hop4up=sum(hop[a,b]>=4 for a,b in cl),clashes=len(cl))

def solve(rows0):
 pairs=[('R_W1','R_BASE'),('R_W2','R_BASE'),('R_W1','R_ZERO'),('R_W2','R_ZERO'),('R_W2','R_W1'),('P_W2_MAIN','P_BASE')]
 for policy in ['_UNCOND','_TRIG']:
  pairs.extend([(a+policy,b+policy) for a,b in [('P_W1','P_ZERO'),('P_W2','P_ZERO'),('P_W2','P_W1')]])
 records=[];details=[];heads=[];swap=[]
 for (i,sd),variants in rows0.items():
  s=sample(i); table={a:get_events(s,a,sd) for a in sorted(set(variants.values()))}
  common=dict(id=i,seed=sd,parent=rows[i]['parent'],stratum=rows[i]['stratum'],panel=rows[i]['panel'])
  for a,g in variants.items():
   p=table[g]
   if p:
    heads.append(dict(**common,arm=a,nonbond_pairs=p.clashes,hop2=p.hop2,hop3=p.hop3,hop4plus=p.hop4up,
      nonbond_failed=int(p.clashes>0),any_eligible=int(p.hop3+p.hop4up>0),only_excluded=int(p.hop2>0 and p.hop2==p.clashes)))
  for a,b in pairs:
   x,y=table[variants[a]],table[variants[b]]
   info=dict(**common,left=a,right=b)
   if x is None or y is None:continue
   same=int(x.sel.keys()==y.sel.keys())
   if a.startswith('R_') or a.startswith('P_W1'):assert same
   # Hold the right-hand readout exactly fixed; discard no comparable rows.
   if same:
    fixed=rawscore(s,NS(**x.z),y.sel,x.ob)
    assert x.r['physical']==fixed['physical']
    swap.append(dict(**info,same_options=int(x.sel==y.sel),before=y.r['success'],after_pose=fixed['success'],after=x.r['success'],
     pose_net=fixed['success']-y.r['success'],options_net=x.r['success']-fixed['success'],
     length_pose=fixed['bad_length']-y.r['bad_length'],direction_pose=fixed['bad_direction']-y.r['bad_direction']))
   for k in counts:
    here=x.ev[k];old=y.ev[k]
    records.append(dict(**info,metric=k,same_edges=same,left_count=len(here),right_count=len(old),
        added=len(here-old),removed=len(old-here),shared=len(here&old),net=len(here)-len(old)))
    if here!=old:details.append(dict(**info,metric=k,added_ids=json.dumps(sorted(here-old)),removed_ids=json.dumps(sorted(old-here))))
 return records,details,heads,swap

def pool(rows0,keys,counters):
 total={}
 for x in rows0:
  for sc in ['all',x['stratum'],x['panel']]:
   key=(sc,*(x[k] for k in keys))
   r=total.setdefault(key,dict(scope=sc,**{k:x[k] for k in keys},n=0,**{c:0 for c in counters}))
   r['n']+=1
   for c in counters:r[c]+=x[c]
 return list(total.values())

def main():
 guardfiles()
 c.archive=PREV;setup('cpu',False);activate('R_ZERO')
 data=defaultdict(dict)
 for r in listed(O/'PER_TRAJECTORY_RESULTS.csv'):
  data[int(r['id']),int(r['seed'])][r['report']]=r['selected']
 assert len(data)==384 and all(len(i)==13 for i in data.values())
 records,details,heads,swap=solve(data)
 files=[('CONTACT_EVENTS',pool(records,['left','right','metric'],['same_edges','left_count','right_count','added','removed','shared','net'])),
        ('checks/changed_contact_ids',details),('checks/hops_by_endpoint',heads),
        ('HOP_RESIDUALS',pool(heads,['arm'],['nonbond_pairs','hop2','hop3','hop4plus','nonbond_failed','any_eligible','only_excluded'])),
        ('checks/coordinate_only',swap),('MECHANISM',pool(swap,['left','right'],['same_options','before','after_pose','after','pose_net','options_net','length_pose','direction_pose']))]
 for fn,rr in files:export(O/(fn+'.csv'),rr)
 print('Full raw graph and contact check complete',len(heads),len(records),len(swap))
if __name__=='__main__':main()
