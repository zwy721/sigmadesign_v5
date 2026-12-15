"""Static competition proof on the complete frozen option domains. Ranking sees only logits."""
from engine import *
import torch.nn.functional as F

@lru_cache(1200)
def competitors(i):
 s=sample(i)
 assert rows[i]['split'] in ('train','dev')
 L=s.l;target=labels(i)['targets'];y,K=supervision(L,target)
 assert target['method']=='rms-soft-ce-v1'
 pos=(y==1).nonzero().flatten().tolist()
 neg=(y==0).nonzero().flatten().tolist()
 diag=Counter(true=len(pos),negative=len(neg),unsupported=len(target['unreachable']),
              template_valid=len(K),template_multi=sum(len(v.mask)>1 for v in K.values()))
 domains={}
 if target['unreachable']:
  diag['uncertain_molecules']=1
  diag['uncertain_pairs']=len(pos)*len(neg)
  return domains,dict(diag)
 # Same key and local orbit, independent of identical-fragment exchange.
 # This conservative superset excludes even pairs whose joint equivalence is ambiguous.
 site=[]
 for f,local in L.ends:
  body=L.bodies[f];atom=int(body['site'][local])
  orbit=int(body['permutations'][:,atom].min())
  site.append((body['key'],orbit))
 equivalence=[tuple(sorted((site[a],site[b]))) for a,b in L.pairs.tolist()]
 truth_keys={equivalence[p] for p in pos}
 compat=defaultdict(set)
 for f,body in enumerate(L.bodies):
  off=int(L.candidate_offsets[f])
  for pattern in body['patterns']:
   active={off+int(j) for j in pattern}
   for x in active:compat[x].update(active-{x})
 # A direction may be a valid single-use slot even if its compatibility set is empty.
 atoms=s.atoms.tolist()
 frags=s.f[s.atoms].tolist()
 tables={};allowed={}
 for e,(a,b) in enumerate(frags):
  opts=L.options[e]
  assert a<b and bool((opts[:,2]==1).all())
  z=[(u,v) for u,v in opts[:,:2].tolist() if u in compat and v in compat]
  if not z or min(s.cap[j] for j in atoms[e])<1:continue
  tables[e]=z
  allowed[e]={a:{u for u,v in z},b:{v for u,v in z}}
 for p in pos:
  if p not in tables:
   diag['infeasible_true']+=1
   continue
  chosen=[]
  for n in neg:
   if equivalence[n] in truth_keys:
    diag['orbit_excluded']+=1;continue
   if n not in tables:
    diag['infeasible_wrong']+=1;continue
   shared=set(frags[p])&set(frags[n])
   if not shared:continue
   overlap=set(atoms[p])&set(atoms[n])
   if any(s.cap[x]<2 for x in overlap):
    diag['capacity']+=1
   elif any(not any(compat[x]&allowed[n][f] for x in allowed[p][f]) for f in shared):
    diag['pattern']+=1
   elif len(shared)==2:
    # Same pair of fragments. Both sides must work in a single pair of options.
    if any(u in compat[a] and v in compat[b] for a,b in tables[p] for u,v in tables[n]):
     diag['compatible_overlap']+=int(bool(overlap));continue
    diag['coupled']+=1
   else:
    diag['compatible_overlap']+=int(bool(overlap));continue
   chosen.append(n)
  if chosen:domains[p]=tuple(chosen)
 diag['usable_true']=len(domains)
 diag['pool']=sum(map(len,domains.values()))
 return domains,dict(diag)

def hard_pairs(i,k,values):
 if k==0:return []
 pool,_=competitors(i)
 # Scores from predict_bonds, already symmetrized, SINGLE minus NoBond.
 pairs=[(p,n) for p,ns in pool.items() for n in sorted(ns,key=lambda j:(-float(values[j]),j))[:2]]
 return sorted(pairs,key=lambda xy:(-float(values[xy[1]]),xy[0],xy[1]))[:16]

def term(score,pairs):
 if not pairs:return score.sum()*0.
 src,dst=torch.as_tensor(pairs,dtype=torch.long,device=score.device).T
 return F.softplus(score[dst]-score[src]).mean()

def audit():
 index('train');setup(net=False)
 outputs=[]
 # Independently enumerate witnesses for sampled positives and compatible negatives.
 checks=Counter()
 for i in ids_for('train')+ids_for('dev',32):
  s=sample(i);pool,diag=competitors(i)
  outputs.append(dict(id=i,split=rows[i]['split'],N=s.n,**diag))
  if len(outputs)>48:continue
  y,_=supervision(s.l,labels(i)['targets'])
  for p,ns in pool.items():
   for n in ns[:2]:
    assert int(y[p])==1 and int(y[n])==0
    if s.count[p]*s.count[n]>500:continue
    for a in range(s.count[p]):
     for b in range(s.count[n]):
      try:options(s,{p:a,n:b})
      except (AssertionError,StopIteration):continue
      raise AssertionError(('feasible pair admitted',i,p,n,a,b))
    checks['complete_pair_exhaustions']+=1
  if pool:
   x=torch.linspace(-1,1,len(y),requires_grad=True)
   assert not hard_pairs(i,0,x.detach().numpy())
   pairs=hard_pairs(i,17,x.detach().numpy())
   loss=term(x,pairs);loss.backward()
   assert 0<len(pairs)<=16
   assert max(Counter(p for p,n in pairs).values())<=2
   assert all(x.grad[p]<0 and x.grad[n]>0 for p,n in pairs)
   checks['gradient_signs']+=1
 export(O/'checks/rank_domain.csv',outputs)
 assert all(checks.values()) and len(checks)==2
 out=dict(proof=dict(checks),domain_hash=digest(O/'checks/rank_domain.csv'),source=digest(__file__))
 for split in ['train','dev']:
  values=[v for v in outputs if v['split']==split]
  out[split]={key:sum(v.get(key,0) for v in values) for key in set().union(*values)-{'id','split','N'}}
  out[split].update(molecules=len(values),no_pairs=sum(not v.get('pool') for v in values))
 dump(O/'checks/rank_domain.json',out)
 print(out)
if __name__=='__main__':audit()
