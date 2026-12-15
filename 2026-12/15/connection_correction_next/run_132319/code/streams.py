"""Deterministic acquisition manifests and arm-specific plans, one 1k block at a time."""
from engine import *
from data import PREV

def manifest_for(src):return O/'state_index'/(src+'.json')
def build_index(src):
 root=O/'samples'/src
 path=manifest_for(src)
 if path.exists():
  frozen=readj(path)
  assert frozen['version']==version and frozen['model']==readj(root/'version.json') and frozen['source_results_sha']==digest(root/'results.csv')
  return frozen
 entries=listed(root/'results.csv')
 model=readj(root/'version.json')
 assert model['protocol']==version
 origin='dev' if src=='mini_C0' else 'train'
 idx={};counts=Counter()
 assert len(entries)==len({(x['id'],x['seed']) for x in entries})
 for x in entries:
  i=int(x['id']);sd=int(x['seed']);tag=pkey(i,sd)
  assert rows[i]['split']==origin
  fn=root/(tag+'.pt');log=root/(tag+'.json')
  raw=saved(fn)
  assert raw['id']==i and raw['seed']==sd and raw['version']==version and raw['input_sha']==rows[i]['input_sha']
  assert raw['source']==model and raw['model']==model['model']
  ks=[k for k in proto['training']['state_keys'] if k<=raw['nfe']]
  assert [f['k'] for f in raw['frames']]==ks and (raw['status']=='ok')==(17 in ks)
  for f in raw['frames']:
   assert f['model']==model['model'] and f['t']==proto['time'][f['k']]
   assert torch.isfinite(f['h']).all()
   counts[f['k']]+=1
  idx[tag]=dict(id=i,parent=int(rows[i]['parent']),seed=sd,status=raw['status'],reason=x['failure_class'],sha=digest(fn),
      steps=ks,signatures=[f['sig'] for f in raw['frames']],mapping=raw['layout_sig'],json_sha=digest(log))
 assert len(idx)==len(entries)
 if src=='train_C0':
  assert len(idx)==2000
  assert set(idx)=={pkey(i,sd) for i in ids_for('train') for sd in proto['train_seeds']}
 if src=='mini_C0':assert len(idx)==32
 result=dict(version=version,model=model,source_results_sha=digest(root/'results.csv'),sampler=digest(O/'SAMPLER.json'),
             counts={str(k):v for k,v in counts.items()},rows=idx)
 lock(path,result)
 print('indexed',src,len(idx),counts)
 return result

@lru_cache(5)
def state_index(src):
 return readj(manifest_for(src))

@lru_cache(64)
def record(i,sd,folder='train_C0'):
 tag=pkey(i,sd)
 ref=state_index(folder)['rows'][tag]
 file=O/'samples'/folder/(tag+'.pt')
 assert digest(file)==ref['sha']
 a=saved(file);s=sample(i)
 assert a['version']==version and tuple(a['keys'])==s.keys
 assert a['layout_sig']==hash_t(s.l.q,s.f,s.l.site_atom,s.l.pairs)==ref['mapping']
 assert [x['sig'] for x in a['frames']]==ref['signatures']
 return a

def prepare_frame(slot):
 i,sd,k,j,source=slot
 if j: # time alone is needed for the marginal
  assert k!=0 and source=='noise'
  return i,sd,dict(k=k,t=proto['time'][k],sig='noise-'+str(k)),j
 f=next(f for f in record(i,sd,source)['frames'] if f['k']==k)
 return i,sd,f,0

def available(src):
 data=state_index(src)
 pool=defaultdict(lambda:defaultdict(list))
 for r in data['rows'].values():
  i=r['id']
  assert rows[i]['split']=='train'
  for k in r['steps']:
   phase_id=-1 if k==0 else 3 if k==17 else phase(k)
   pool[i][phase_id].append([i,r['seed'],k])
 return pool

def schedule(block,fresh=None):
 # Each 1000-step block has two visits per training parent, two observations per visit.
 # Random streams shuffle visits, not labels, scores, or outcomes.
 assert 1<=block<=30
 pop=ids_for('train')
 assert len(pop)==len(set(pop))==1000
 seed=821043+block*713
 r=random.Random(seed)
 old=available('train_C0')
 st=available(fresh) if fresh else {}
 def ok(pool,i,finish=False):
  return (3 in pool[i]) if finish else any(j in pool[i] for j in (0,1,2))
 def mid(pool,i,turn):
  valid=[k for k in (0,1,2) if k in pool[i]]
  if not valid:return [i,proto['train_seeds'][turn%2],[2,6,14][turn%3]]
  rngp=random.Random(7183+i)
  rngp.shuffle(valid)
  j=valid[turn%len(valid)]
  cand=sorted(pool[i][j])
  random.Random(1853+i+j).shuffle(cand)
  return cand[(turn//len(valid))%len(cand)]
 def end(pool,i,turn):
  choices=sorted(pool[i][3])
  return choices[(turn+i)%len(choices)]
 def couple(v,source):
  i,sd,k=v
  return [[i,sd,k,1,'noise'],[i,sd,k,0,source] if source else [i,sd,k,2,'noise']]
 parent={}
 for epoch in range(2):
  order=pop.copy();random.Random(821043+2*(block-1)+epoch).shuffle(order)
  for j,i in enumerate(order):parent[epoch*1000+j]=i
 assert all(parent[a]!=parent[a+1] for a in range(0,2000,2))
 # As in r1 one noise/replay visit and one double-noise visit at each update.
 ctrl={};c_replay=set()
 for step in range(1000):
  a=2*step;b=a+1
  use=a+(step+1)%2
  if not ok(old,parent[use]):use=a+b-use
  if ok(old,parent[use]):c_replay.add(use)
 # An entirely interrupted pair gets marginal observations only. Balance quota elsewhere.
 extra=[a for a in parent if a not in c_replay and ok(old,parent[a])]
 r.shuffle(extra);c_replay.update(extra[:1000-len(c_replay)])
 for a,i in parent.items():
  ctrl[a]=couple(mid(old,i,2*(block-1)+a//1000),'train_C0' if a in c_replay else None)
 full={};assigned=set()
 def assign(count,eligible,fn,prefer=True):
  keys=[a for a,i in parent.items() if a not in assigned and eligible(a,i)]
  r.shuffle(keys)
  keys.sort(key=lambda a:(a in c_replay)!=prefer)
  assert len(keys)>=count,(len(keys),count,block)
  for a in keys[:count]:
   full[a]=fn(a,parent[a])
   assigned.add(a)
 if fresh:
  assign(50,lambda a,i:i in st and ok(st,i,True),lambda a,i:couple(end(st,i,block+a//1000),fresh))
  assign(400,lambda a,i:i in st and ok(st,i),lambda a,i:couple(mid(st,i,2*(block-1)+a//1000),fresh))
 assign(50 if fresh else 100,lambda a,i:ok(old,i,True),lambda a,i:couple(end(old,i,block+a//1000),'train_C0'))
 assign(400 if fresh else 800,lambda a,i:ok(old,i),lambda a,i:couple(ctrl[a][0][:3],'train_C0'))
 assign(100,lambda a,i:True,lambda a,i:couple([i,proto['train_seeds'][(block+i+a//1000)%2],17],None),False)
 assign(200,lambda a,i:True,lambda a,i:[[i,sd,0,0,'train_C0'] for sd in proto['train_seeds']],False)
 for a in parent:
  if a not in assigned:full[a]=couple(ctrl[a][0][:3],None)
 plan=[dict(ctrl=ctrl[a]+ctrl[a+1],full=full[a]+full[a+1]) for a in range(0,2000,2)]
 summary={}
 for name in ('ctrl','full'):
  cnt=Counter();frequency=Counter();ks=Counter();ns=Counter()
  for d in plan:
   assert [z[0] for z in d['ctrl']]==[z[0] for z in d['full']]
   for i,sd,k,j,src in d[name]:
    assert rows[i]['split']=='train' and ((j>0)==(src=='noise'))
    frequency[i]+=1;ns[rows[i]['N']]+=1;ks[str(k)]+=1
    if j==0:
     assert k in state_index(src)['rows'][pkey(i,sd)]['steps']
    cnt['prior' if k==0 else ('end_' if k==17 else 'mid_')+('fresh' if src==fresh else 'noise' if j else 'old')]+=1
  assert len(frequency)==1000 and set(frequency.values())=={4}
  if name=='ctrl':assert cnt==Counter(mid_noise=3000,mid_old=1000)
  elif fresh:assert cnt==Counter(prior=400,mid_noise=2400,mid_old=400,mid_fresh=400,end_noise=300,end_old=50,end_fresh=50)
  else:assert cnt==Counter(prior=400,mid_noise=2400,mid_old=800,end_noise=300,end_old=100)
  summary[name]=dict(quota=dict(cnt),times=dict(ks),parents=len(frequency),observations_by_N=dict(ns))
 return plan,summary

def schedule_file(block,fresh):
 path=O/'plans'/('b%02d_%s.json'%(block,fresh or 'initial'))
 sources={k:digest(manifest_for(k)) for k in ['train_C0',fresh] if k}
 if not path.exists():
  plan,info=schedule(block,fresh)
  lock(path,dict(version=version,sources=sources,block=block,stream=plan,summary=info,source=digest(__file__)))
 v=readj(path)
 assert v['version']==version and v['sources']==sources and v['source']==digest(__file__)
 return v['stream'],dict(path=str(path),sha=digest(path),summary=v['summary'],sources=sources)

