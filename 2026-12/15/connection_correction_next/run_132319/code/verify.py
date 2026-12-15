from learn import *
from data import PREV

def gradient_probe():
 spec=dict(lr=.0001,rank=.2)
 m,op,params=create(spec)
 slots=[];real=[]
 for i,sd in [proto['regression'][j] for j in [0,1,2,4]]:
  k=[0,2,12,17][len(slots)]
  f=next(q for q in saved(O/'checks'/(pkey(i,sd)+'.pt')) if q['k']==k)
  real.append((i,sd,f,0));slots.append([i,sd,k,0,'train_C0'])
 xy=reads(real)
 # Compare actual bidirectional inference decision, not a surrogate dot product.
 diffs=[]
 with torch.no_grad():
  for slot,(o,h,sig) in zip(slots,xy):
   ctx,=m([o],[h]);b=m.predict_bonds(ctx)
   v=heads(sample(slot[0]),o,h)
   assert np.array_equal(v[0],(b[:,1]-b[:,0]).cpu().numpy())
   diffs.append(float(np.max(np.abs(v[0]-(b[:,1]-b[:,0]).cpu().numpy()))))
 obj,losses,info=criterion(m,xy,slots,spec,True)
 ref=connection_loss(m,m([x[0] for x in xy],[x[1] for x in xy]),[labels(x[0])['targets'] for x in slots])[0]
 assert torch.allclose(obj-.2*losses['rank'],ref)
 g=torch.autograd.grad(losses['rank'],params,allow_unused=True,retain_graph=True)
 norms={n:float(t.norm()) if t is not None else 0. for n,t in zip([k for k,w in m.named_parameters() if w.requires_grad],g)}
 assert sum(norms.values())>0 and all(k.startswith('bond_head.') for k,v in norms.items() if v>0)
 assert not any(x.requires_grad for x in c.enc.parameters())
 total_g=torch.autograd.grad(obj,params,allow_unused=True)
 m.zero_grad(set_to_none=True)
 for j in [0,2]:
  part=criterion(m,xy[j:j+2],slots[j:j+2],spec)[0]
  (part*.5).backward()
 err=max(float((g-p.grad).abs().max()) for g,p in zip(total_g,params) if g is not None)
 assert err<.0001,err
 assert digest_model(c.dec)==digest_model(m)
 info=dict(info)
 print('gradient probe',c.dev,info,err,sum(norms.values()))
 dump(O/'checks'/('gradient_'+str(c.dev).split(':')[0]+'.json'),dict(device=str(c.dev),protocol=version,source=digest(__file__),
    untrained_C0_copy=True,slots=slots,max_abs_inference_logits_error=diffs,rank_grad=norms,loss={k:float(v.detach()) for k,v in losses.items()},
    original=float(ref.detach()),supervision=info,microbatch_grad_max_error=err,trained=sum(p.numel() for p in params)))

@torch.no_grad()
def feature_probe():
 jobs=jobs_for(ids_for('train'),proto['train_seeds'],listed(O/'train_manifest.csv'))
 group=next(jobs[j:j+4] for j in range(0,len(jobs),4) if all(record(i,sd)['nfe']==17 for i,sd in jobs[j:j+4]))
 tests=[]
 for k in (0,2,14,17):
  inputs=[(i,sd,next(v for v in record(i,sd)['frames'] if v['k']==k),0) for i,sd in group]
  points=reads(inputs)
  matched=connector_features([p[0] for p in points],[rng(i,sd,k,'connection_frame') for i,sd in group],k)
  for (ob,h,sig),(_,v),(i,sd) in zip(points,matched,group):
   s=sample(i)
   if k!=17:
    pred=select(s,heads(s,ob,h))[0]
    assert pred==record(i,sd)['decisions'][k]['attempts'][0]['graph']
   delta=float((h-v).abs().max())
   assert torch.allclose(h,v,atol=1.e-5,rtol=1.e-5),(i,sd,k,delta)
   tests.append(dict(id=i,seed=sd,k=k,t=float(ts[k]),sig=sig,identical=bool(torch.equal(h,v)),max_error=delta))
  if k==0:continue
  noise=reads([prepare_frame((i,sd,k,1,'noise')) for i,sd in group])
  check=connector_features([v[0] for v in noise],[seed_noise(i,sd,k,1)+3209 for i,sd in group],k)
  for (o,h,sig),(_,g),info in zip(noise,check,tests[-len(group):]):
   assert torch.allclose(h,g,atol=1.e-5,rtol=1.e-5)
   info['noise_hook_delta']=float((h-g).abs().max())
   assert torch.equal(o.time,ts[k])
 dump(O/'checks/features.json',dict(version=version,tests=tests))

def engineering():
 g=listed(O/'samples/train_C0/results.csv')
 base={pkey(int(x['id']),int(x['seed'])):x for x in listed(PREV/'samples/train_C0/results.csv')}
 changes=[];out=Counter()
 for x in g:
  key=pkey(int(x['id']),int(x['seed']));old=base[key]
  assert x['init']==old['init']
  out.update(n=1,failed_before=int(old['status']!='ok'),failed_now=int(x['status']!='ok'),
      retried=int(int(x['retry_events'])>0),rescued=int(old['status']!='ok' and x['status']=='ok'),
      success_before=int(old['success']),success_now=int(x['success']),physical_before=int(old['physical']),physical_now=int(x['physical']))
  if old['status']!='ok':
   out['rescued_success']+=int(x['success']);out['rescued_physical']+=int(x['physical'])
  if old['terminal']!=x['terminal'] or old['status']!='ok':
   out['other_terminal_changes']+=int(old['status']=='ok')
   changes.append(dict(key=key,status_before=old['status'],status_now=x['status'],success_before=old['success'],success_now=x['success'],retries=x['retry_events'],changed=old['terminal']!=x['terminal']))
 export(O/'checks/engineering_pairs.csv',changes)
 dump(O/'checks/engineering.json',dict(out))
 return out

if __name__=='__main__':
 index('train');setup('cpu');gradient_probe()

