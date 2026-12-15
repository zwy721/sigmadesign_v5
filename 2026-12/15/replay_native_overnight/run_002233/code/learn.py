"""Time-matched fresh optimization. Never use the conditioned native graph as input."""
from engine import *
from sigmadesign5.objective import connection_loss
from sigmadesign5 import soft_labels
import gc
@lru_cache(96)
def item(file):
 a=saved(file);s=sample(a['id'])
 assert a['version']==version and tuple(a['keys'])==s.keys
 assert [f['k'] for f in a['frames']]==[k for k in range(2,17,2) if k<=a['nfe']]
 return a
def record(i,sd,folder='train_C0'):
 return item(O/'samples'/folder/(pkey(i,sd)+'.pt'))
def training_plan():
 p=O/'pair_stream.json'
 if p.exists():return readj(p)
 valid=defaultdict(lambda:defaultdict(list))
 counts=Counter();coverage=[]
 for i in ids_for('train'):
  ns=0
  for sd in proto['train_seeds']:
   r=record(i,sd)
   assert r['id']==i and r['seed']==sd
   counts[r['status']]+=1
   for f in r['frames']:
    k=f['k']
    assert f['sig']==frame_sig(sample(i),f['T'],f['R'],k,sd)
    assert torch.isfinite(f['h']).all()
    valid[i][phase(k)].append([i,sd,k]);ns+=1
  coverage.append(dict(id=i,parent=rows[i]['parent'],frames=ns,**{f'p{j}':len(valid.get(i,{}).get(j,[])) for j in range(3)}))
 export(O/'coverage.csv',coverage)
 print('valid replay sources',len(valid),counts)
 # Shuffled parent cycles. Round-robin over nonempty stages, then the
 # (seed,k) pairs in each stage, with fixed offsets per parent.
 perm={}
 for i,v in valid.items():
  phases=sorted(v);random.Random(7183+i).shuffle(phases)
  perm[i]=phases
  for j,pairs in v.items():random.Random(1853+i+j).shuffle(pairs)
 events=[];pop=sorted(perm)
 assert len(pop)>1
 for epoch in range(1+60000//len(pop)):
  parents=pop.copy();random.Random(821043+epoch).shuffle(parents)
  if len(events)%2==1 and events[-1][0]==parents[0]:parents[0],parents[1]=parents[1],parents[0]
  for i in parents:
   j=perm[i][epoch%len(perm[i])];candidates=valid[i][j]
   events.append(candidates[(epoch//len(perm[i]))%len(candidates)])
 stream=[events[j:j+2] for j in range(0,60000,2)]
 assert all(a[0]!=b[0] for a,b in stream)
 lock(p,stream)
 return stream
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
  assert frame_sig(s,f['T'],f['R'],k,sd)==f['sig']
  if j==0:
   output[a]=(reconstruct(s,f,sd),f['h'].to(c.dev),f['sig'])
   continue
  # Raw t and local frame exactly as in build_connection_inputs. Translation
  # is diffused in native units then converted back to A once for place.
  fr=labels(i)['fragments'];n=len(fr)
  T0=torch.tensor([v['T0'] for v in fr],dtype=torch.float32,device=c.dev)
  R0=torch.tensor([v['R0'] for v in fr],dtype=torch.float32,device=c.dev)
  time0=ts[k].expand(n).to(c.dev)
  u=seed_noise(i,sd,k,j);torch.manual_seed(u)
  noisy=c.d.diffuser.forward_marginal(T0/SCALE,R0,time0)
  T=noisy['T_t'].float().cpu();R=noisy['R_t'].float().cpu()
  validate(s,T,R)
  obs=place(s.l,s.pk,R,T*SCALE,ts[k])
  sig=side(('isolated-marginal-v1',version,rows[i]['input_sha'],f['sig'],hash_t(T,R,ts[k]),u,str(c.dev)))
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
   if shutil.disk_usage(O).free>8*2**30:atomic(path,dict(sig=sig,h=h.cpu().clone()))
   output[a]=(o,h,sig)
 for (ob,h,sig) in output:
  assert h.shape==(len(ob.graph.x),c.enc.width) and not h.requires_grad
 return output
def get_pair(batch,step,recipe):
 inputs=[];rep=[];targets=[];stream=[]
 for order,(i,sd,k) in enumerate(batch):
  r=record(i,sd)
  f=next(x for x in r['frames'] if x['k']==k)
  assert rows[i]['split']=='train'
  use_replay=recipe['ratio']==.5 or order==(step%2)
  inputs.extend([(i,sd,f,1),(i,sd,f,2)])
  rep.extend([False,use_replay])
  targets.extend([labels(i)['targets']]*2)
  stream.append((i,sd,k,f['t'],f['sig'],use_replay))
 return inputs,rep,targets,stream
def materialize(inputs,rep):
 x=reads(inputs)
 y=[a if not take else reads([(*args[:3],0)])[0] for a,take,args in zip(x,rep,inputs)]
 assert all(torch.equal(a[0].time,b[0].time) and a[0].layout is b[0].layout for a,b in zip(x,y))
 return x,y
def models_pair(recipe):
 models=[];opts=[];params=[];manifest=[]
 for _ in range(2):
  dec=copy.deepcopy(c.dec).eval()
  heads=[];shared=[]
  for name,w in dec.named_parameters():
   head=name.split('.')[0] in proto['training']['trainable']
   w.requires_grad_(head or recipe['shared'])
   if w.requires_grad:(heads if head else shared).append(w)
  groups=[dict(params=heads,lr=recipe['lr'])]
  if shared:groups.append(dict(params=shared,lr=recipe['lr']*.1))
  opt=torch.optim.AdamW(groups,weight_decay=.0001)
  models.append(dec);params.append(heads+shared);opts.append(opt)
  if not manifest:
   manifest=[dict(name=k,shape=list(v.shape),elements=v.numel(),train=v.requires_grad,lr=next((g['lr'] for g in groups if any(v is x for x in g['params'])),0.)) for k,v in dec.named_parameters()]
 assert digest_model(c.dec)==digest_model(models[0])==digest_model(models[1])
 assert not any(p.requires_grad for p in c.enc.parameters())
 return models,opts,params,manifest
def loss_grad(m,params,points,targets):
 ctx=m([e[0] for e in points],[e[1] for e in points])
 loss,ce,temp=connection_loss(m,ctx,targets,template_weight=1.)
 if not torch.isfinite(loss):raise FloatingPointError('non-finite supervision')
 (loss*(len(points)/4.)).backward()
 return torch.stack([loss.detach(),ce.detach(),temp.detach()])*len(points)/4.
def paired_step(models,opts,params,batch,step,recipe,micro):
 inputs,rep,targets,stream=get_pair(batch,step,recipe)
 for opt in opts:opt.zero_grad(set_to_none=True)
 out=[0,0];sigs=[[],[]]
 for j in range(0,4,micro):
  seg=slice(j,j+micro)
  xy=materialize(inputs[seg],rep[seg])
  for index,m in enumerate(models):
   out[index]=out[index]+loss_grad(m,params[index],xy[index],targets[seg])
   sigs[index].extend(x[2] for x in xy[index])
 stats=[]
 for i,(m,p) in enumerate(zip(models,params)):
  norm=torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
  assert all(w.grad is None for w in m.parameters() if not w.requires_grad)
  stats.append(dict(total=float(out[i][0]),bond=float(out[i][1]),template=float(out[i][2]),grad=float(norm),sigs=sigs[i]))
 for opt in opts:opt.step()
 return dict(step=step,stream=stream,A=stats[0],B=stats[1],micro=micro)
def run_training(recipe,target,until,test_only=False):
 reset_global()
 plan=training_plan()
 name=recipe['name'];dest=O/'models'/name;dest.mkdir(exist_ok=True,parents=True)
 models,opts,params,manifest=models_pair(recipe)
 lock(dest/'parameters.json',manifest)
 spec=dict(recipe=recipe,protocol=version,plan=digest(O/'pair_stream.json'),code=digest(__file__),start_model=digest_model(c.dec),native=digest_model(c.enc))
 lock(dest/'spec.json',spec)
 frozen=lambda key: not recipe['shared'] and key.split('.')[0] not in proto['training']['trainable']
 start_frozen=digest_model(c.dec,frozen)
 def checkpoint(step,micro):
  for branch,m,opt in zip('AB',models,opts):
   assert digest_model(m,frozen)==start_frozen
   assert not any(not torch.isfinite(p).all() for p in m.parameters())
   assert all(torch.isfinite(v).all() for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
   fp=dest/f'{branch}_{step:05d}.pt'
   atomic(fp,dict(decoder=m.state_dict(),optimizer=opt.state_dict(),step=step,cursor=step,rng=random_state(),spec=spec,branch=branch,micro=micro))
  assert digest_model(c.enc)==spec['native']
  pair={a:dict(path=str(dest/f'{a}_{step:05d}.pt'),sha=digest(dest/f'{a}_{step:05d}.pt')) for a in 'AB'}
  dump(dest/'latest.json',dict(step=step,files=pair))
  dump(O/'latest.json',dict(model=name,step=step,files=pair))
  print('checkpoint',name,step,flush=True)
 current=0;micro=4
 if (dest/'latest.json').exists():
  latest=readj(dest/'latest.json');current=latest['step']
  for branch,m,opt in zip('AB',models,opts):
   v=latest['files'][branch];assert digest(v['path'])==v['sha']
   state=saved(v['path']);assert state['spec']==spec and state['step']==state['cursor']==current and state['branch']==branch
   m.load_state_dict(state['decoder']);opt.load_state_dict(state['optimizer']);micro=state['micro']
  restore(state['rng']);del state
  print('full resume',name,current)
 if current>=target:return
 wall=time.time();stage='training_'+name
 progress(stage,steps=dict(A=current,B=current),target=target,train_pid=os.getpid(),worker_pids=[])
 with (dest/'curve.jsonl').open('a',buffering=1) as outlog:
  for step in range(current+1,target+1):
   if time.time()>=until:
    if (step-1)%1000:checkpoint(step-1,micro)
    raise TimeoutError('training cut-off')
   while True:
    try:
     rec=paired_step(models,opts,params,plan[step-1],step,recipe,micro);break
    except torch.cuda.OutOfMemoryError:
     if micro==1 or any(next(iter(op.state.values()),{}).get('step',torch.tensor(step-1)).item()>=step for op in opts):raise
     for opt in opts:opt.zero_grad(set_to_none=True)
     micro//=2;torch.cuda.empty_cache()
     logdecision(f'{name} step {step} OOM，两组共同改为 micro={micro}，累积到四例。')
    except Exception:
     atomic(dest/'training_incident.pt',dict(step=step,recipe=recipe,batch=plan[step-1],rng=random_state(),error=traceback.format_exc()))
     raise
   elapsed=time.time()-wall
   rec['wall_s']=elapsed;rec['utc']=time.time()
   print(json.dumps(rec,allow_nan=False),file=outlog)
   if step%1000==0:checkpoint(step,micro)
   if step%50==0 or step==current+1:
    progress(stage,steps={'A':step,'B':step},target=target,eta_s=round(elapsed/(step-current)*(target-step)),loss=[round(rec[a]['total'],4) for a in 'AB'],micro=micro)
    if step>=current+100 and step%100==0 and time.time()+elapsed/(step-current)*(target-step)*.82>until:
     if step%1000:checkpoint(step,micro)
     raise TimeoutError('measured training throughput insufficient')
 with (O/'logs/performance.jsonl').open('a') as f:print(json.dumps(dict(group=stage,n=target-current,wall_s=time.time()-wall)),file=f)
 del models,opts,params
 gc.collect();torch.cuda.empty_cache()
