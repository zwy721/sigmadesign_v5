"""Time-matched fresh optimization. Never use the conditioned native graph as input."""
from streams import *
from competition import competitors,hard_pairs,term
from sigmadesign5.objective import connection_loss
from sigmadesign5 import soft_labels
import gc
def seed_noise(i,sd,k,j):return sid(i,'paired-marginal-v1',sd,k,str(j))
def random_state():
 r=np.random.get_state()
 return dict(py=random.getstate(),numpy=(r[0],r[1].tolist(),r[2],r[3],r[4]),cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)
def restore(r):
 random.setstate(r['py']);s=r['numpy'];np.random.set_state((s[0],np.asarray(s[1],dtype=np.uint32),*s[2:]))
 torch.set_rng_state(r['cpu'])
 if r['gpu'] is not None:torch.cuda.set_rng_state(r['gpu'])
def digest_model(model,which=None):
 h=hashlib.sha256()
 for name,tensor in model.state_dict().items():
  if which is not None and not which(name):continue
  h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def reset_global():
 random.seed(821043);np.random.seed(821043);torch.manual_seed(821043)
@torch.no_grad()
def reads(items):
 """items = (i, replay seed, pre-refresh frame, noise id). 0 means exact recorded state."""
 output=[None]*len(items);todo=[]
 for a,(i,sd,f,j) in enumerate(items):
  s=sample(i);k=f['k']
  if j==0:
   assert frame_sig(s,f['T'],f['R'],k,sd,f['model'])==f['sig']
   output[a]=(reconstruct(s,f,sd),f['h'].to(c.dev),f['sig'])
   continue
  # Raw t and local frame exactly as in build_connection_inputs. Translation
  # is diffused in native units then converted back to A once for place.
  assert k!=0
  fr=labels(i)['fragments'];n=len(fr)
  T0=torch.tensor([v['T0'] for v in fr],dtype=torch.float32,device=c.dev)
  R0=torch.tensor([v['R0'] for v in fr],dtype=torch.float32,device=c.dev)
  time0=ts[k].expand(n).to(c.dev)
  u=seed_noise(i,sd,k,j);torch.manual_seed(u)
  noisy=c.d.diffuser.forward_marginal(T0/SCALE,R0,time0)
  T=noisy['T_t'].float().cpu();R=noisy['R_t'].float().cpu()
  validate(s,T,R)
  obs=place(s.l,s.pk,R,T*SCALE,ts[k])
  sig=side(('isolated-marginal-v1',version,rows[i]['input_sha'],label_index()[i]['label_sha'],digest_of_sampler(),hash_t(T,R,ts[k]),u,str(c.dev)))
  path=O/'features'/sig[:2]/(sig+'.pt')
  if path.exists():
   h=saved(path);assert h['sig']==sig
   output[a]=(obs,h['h'].to(c.dev),sig)
  else:todo.append((a,obs,u,sig,path))
 if todo:
  # Each graph's independent edge-frame stream is invariant to microbatch splits.
  obs=[x[1] for x in todo];b=c.enc.graph(obs)
  src,dst=b.edge_index
  assert torch.equal(b.batch[src],b.batch[dst])
  grp=b.batch[src[b.mask[src]&b.mask[dst]]]
  seeds=[x[2] for x in todo]
  splits=[torch.where(grp==i)[0].to(c.dev) for i in range(len(todo))]
  orig=equiv.init_edge_rot_mat
  def frame(x):
   y=x.new_empty(len(x),3,3)
   for ix,u in zip(splits,seeds):
    torch.manual_seed(u+3209);y[ix]=orig(x[ix])
   return y
  with patch.object(equiv,'init_edge_rot_mat',frame):
   t=torch.stack([x.time for x in obs]).to(c.dev)
   hid=c.d.model(b.to(c.dev),t,return_scalar_features=True)
  assert torch.isfinite(hid).all()
  for (a,o,u,sig,path),h in zip(todo,hid.split([len(x.graph.x) for x in obs])):
   if shutil.disk_usage(O).free>14*2**30:atomic(path,dict(sig=sig,h=h.cpu().clone()))
   output[a]=(o,h,sig)
 for (ob,h,sig) in output:
  assert h.shape==(len(ob.graph.x),c.enc.width) and not h.requires_grad
 return output

@lru_cache(1)
def digest_of_sampler():return digest(O/'SAMPLER.json')
def path_for(arm,step):return O/'models'/arm/f'{step:05d}.pt'
def tag_for(arm,step):return arm+'_'+str(step).zfill(5)
def frozen(key):return key.split('.')[0] not in proto['training']['trainable']

def create(spec):
 m=copy.deepcopy(c.dec).eval()
 for key,p in m.named_parameters():p.requires_grad_(not frozen(key))
 params=[p for p in m.parameters() if p.requires_grad]
 opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.0001)
 assert digest_model(m)==digest_model(c.dec)
 assert not any(p.requires_grad for p in c.enc.parameters())
 return m,opt,params

class ReuseBond:
 """Capture the exact training logits. connection_loss retains its own masks and normalization."""
 def __init__(self,net):
  self.net=net;self.s=[];self.predict_templates=net.predict_templates
 def predict_bonds(self,context):
  b=self.net.predict_bonds(context)
  self.s.append(b[:,1]-b[:,0])
  return b

def criterion(model,points,slots,recipe,inspect=False):
 contexts=model([a[0] for a in points],[a[1] for a in points])
 targets=[labels(x[0])['targets'] for x in slots]
 wrapper=ReuseBond(model)
 base,bond,template=connection_loss(wrapper,contexts,targets,template_weight=1.)
 rank=[];diagnostics=Counter()
 retained=[]
 for (i,sd,k,j,src),score,ctx in zip(slots,wrapper.s,contexts,strict=True):
  assert rows[i]['split']=='train' and float(ctx.obs.time)==proto['time'][k]
  if inspect:
   assert torch.equal(score,model.predict_bonds(ctx)[:,1]-model.predict_bonds(ctx)[:,0])
  diag=competitors(i)[1]
  diagnostics.update({u:diag[u] for u in ('true','template_multi','template_valid','unsupported')})
  values=score.detach().cpu().numpy()
  pairs=hard_pairs(i,k,values)
  diagnostics.update(n=1,nprior=int(k==0),empty=int(not pairs),eligible=int(k!=0),empty_nonprior=int(k!=0 and not pairs),
        pairs=len(pairs),right=sum(int(values[p]>values[n]) for p,n in pairs))
  rank.append(term(score,pairs))
  if recipe.get('retain',0)>0 and k>0:
   y,_=supervision(sample(i).l,labels(i)['targets'])
   with torch.no_grad():
    old=c.dec.predict_bonds(ctx)
    hits=(y.to(score.device)==1)&(old[:,1]>=old[:,0])
   diagnostics['retained_targets']+=int(hits.sum())
   retained.append(torch.nn.functional.softplus(-score[hits]).mean() if hits.any() else score.sum()*0)
  else:retained.append(score.sum()*0)
 rank=torch.stack(rank).mean();keep=torch.stack(retained).mean()
 total=base+recipe['rank']*rank+recipe.get('retain',0)*keep
 if not torch.isfinite(total):raise FloatingPointError('non-finite supervision')
 return total,dict(bond=bond,template=template,rank=rank,keep=keep,total=total),diagnostics

def views(slots,needed):
 # A single tensor tuple per slot. FULL and RANK share views; CONTROL noises
 # are materialized first, independent of the other branch's term or graph.
 known={};out={}
 for key in ['ctrl','full']:
  if key not in needed:continue
  unique=list(dict.fromkeys(tuple(q) for q in slots[key] if tuple(q) not in known))
  if unique:known.update(zip(unique,reads([prepare_frame(q) for q in unique]),strict=True))
  out[key]=[known[tuple(q)] for q in slots[key]]
 return out

def train_step(models,recipes,batch,step,micro):
 for _,opt,_ in models.values():opt.zero_grad(set_to_none=True)
 logs={a:dict(sigs=[],counts=Counter(),loss=Counter()) for a in models}
 for first in range(0,4,micro):
  slot={k:t[first:first+micro] for k,t in batch.items()}
  points=views(slot,{r['stream'] for r in recipes.values()})
  for a,(m,opt,params) in models.items():
   rule=recipes[a];key=rule['stream'];xy=points[key]
   loss,parts,diag=criterion(m,xy,slot[key],rule)
   (loss*(micro/4.)).backward()
   row=logs[a];row['sigs'].extend(e[2] for e in xy);row['counts'].update(diag)
   for k,v in parts.items():row['loss'][k]+=v.detach()*(micro/4.)
 stats={}
 for a,(m,opt,params) in models.items():
  norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
  assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
  row=logs[a]
  assert len(row['sigs'])==row['counts']['n']==4
  stats[a]=dict(step=step,arm=a,micro=micro,preclip=float(norm),clipped=int(float(norm)>1.),clip_factor=min(1.,1./(float(norm)+1e-6)),
         sigs=row['sigs'],**{k:float(v) for k,v in row['loss'].items()},**row['counts'])
 if 'FULL' in stats and 'RANK' in stats:assert stats['FULL']['sigs']==stats['RANK']['sigs']
 for a,(m,opt,params) in models.items():
  prev=[p.detach().clone() for p in params] if step==1 or step%250==0 else None
  opt.step()
  if prev:stats[a]['update_norm']=float(torch.stack([(p-q).detach().square().sum() for p,q in zip(params,prev)]).sum().sqrt())
 return stats

def resume_one(arm,spec,model,step):
 m,opt,params=model
 root=O/'models'/arm
 root.mkdir(parents=True,exist_ok=True)
 lock(root/'parameters.json',[dict(name=n,trainable=p.requires_grad,shape=list(p.shape),lr=spec['lr'] if p.requires_grad else 0) for n,p in m.named_parameters()])
 lock(root/'spec.json',spec)
 if not step:return 4,[]
 path=path_for(arm,step);meta=readj(path.with_suffix('.json'))
 assert digest(path)==meta['sha']
 v=saved(path)
 assert v['spec']==spec and v['step']==v['cursor']==step and v['arm']==arm
 for plan in v['plans']:assert digest(plan['path'])==plan['sha']
 m.load_state_dict(v['decoder']);opt.load_state_dict(v['optimizer']);restore(v['rng'])
 return v['micro'],v['plans']
def train_block(recipes,step,fresh,until):
 assert 0<step<=30000 and step%1000==0 and recipes
 target=step;prior=step-1000
 if all(path_for(a,target).with_suffix('.json').exists() for a in recipes):return
 reset_global()
 plan,meta=schedule_file(step//1000,fresh)
 start_native=digest_model(c.enc);start_frozen=digest_model(c.dec,frozen)
 manifest={a:dict(protocol=version,config=r,lr=r['lr'],source=digest(O/'TRAIN_LOCK.json'),C0=digest_model(c.dec),native=start_native) for a,r in recipes.items()}
 models={a:create(r) for a,r in recipes.items()}
 states={a:resume_one(a,manifest[a],models[a],prior) for a in recipes}
 micro=min(v[0] for v in states.values())
 def checkpoint():
  assert start_native==digest_model(c.enc)
  for arm,(m,opt,params) in models.items():
   assert digest_model(m,frozen)==start_frozen
   assert all(torch.isfinite(p).all() for p in params)
   assert all(torch.isfinite(v).all() for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
   path=path_for(arm,target)
   state=dict(arm=arm,decoder=m.state_dict(),optimizer=opt.state_dict(),rng=random_state(),step=target,cursor=target,
              spec=manifest[arm],plans=states[arm][1]+[meta],micro=micro)
   if path.with_suffix('.json').exists():
    assert digest_model(m)==readj(path.with_suffix('.json'))['model_sha']
   else:
    atomic(path,state)
    entry=dict(arm=arm,step=target,path=str(path),sha=digest(path),model_sha=digest_model(m),cursor=target,
               state_in_file=['decoder','optimizer','rng','plans','spec','micro'],plan=meta['sha'])
    dump(path.with_suffix('.json'),entry)
    dump(path.parent/'latest.json',entry)
    print('saved',arm,target,entry['model_sha'])
 t0=time.time();current='training_'+'-'.join(recipes)
 progress(current,active=list(recipes),steps={a:prior for a in recipes},target=target,worker_pids=[],done=0,planned=1000)
 logs=O/'curves';logs.mkdir(exist_ok=True)
 log=logs/(current+f'_{target:05d}.jsonl')
 if log.exists():log.rename(logs/(log.name+'.partial.'+str(time.time_ns())))
 with log.open('w',buffering=1) as f:
  for j,batch in enumerate(plan):
   at=prior+j+1
   if time.time()>=until:raise TimeoutError('training reserve')
   while True:
    try:
     logs_step=train_step(models,recipes,batch,at,micro);break
    except torch.cuda.OutOfMemoryError:
     if micro==1 or any(any(int(v['step'])>=at for v in op.state.values()) for _,op,_ in models.values()):raise
     for _,op,_ in models.values():op.zero_grad(set_to_none=True)
     micro//=2;torch.cuda.empty_cache()
     logdecision(f'第 {at} 步发生 OOM，所有活跃臂共同降为 micro={micro}，有效 batch 仍为 4。')
    except Exception:
     atomic(O/'incidents'/('learning_'+str(time.time_ns())+'.pt'),dict(at=at,recipes=recipes,batch=batch,rng=random_state(),error=traceback.format_exc()))
     raise
   elapsed=time.time()-t0
   for a,v in logs_step.items():print(json.dumps(dict(v,wall_s=elapsed,utc=time.time(),plan=meta['sha']),allow_nan=False),file=f)
   if j==0 or (j+1)%50==0:
    progress(current,steps={a:at for a in recipes},target=target,done=j+1,elapsed_s=round(elapsed,1),eta_s=round(elapsed/(j+1)*(999-j)),micro=micro,
             loss={a:round(v['total'],4) for a,v in logs_step.items()})
   if j>=99 and (j+1)%100==0 and time.time()+elapsed/(j+1)*(999-j)*.8>until:raise TimeoutError('measured shortfall')
 checkpoint()
 with open(O/'logs/performance.jsonl','a') as f:print(json.dumps(dict(group=current,n=1000,arms=len(models),wall_s=time.time()-t0)),file=f)
 del models,states
 gc.collect();torch.cuda.empty_cache()
