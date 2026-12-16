"""Independent CPU replay of raw evaluation; never starts a sampler."""
from probe import *
from collections import Counter,defaultdict
binary='connected physical success collision_ok ok_nonbond ok_overlap ok_protein ok_target ok_direction region_ok absolute valid geometry all_atoms'.split()
counts='pocket_clashes bad_length bad_direction nonbond_clashes hard_overlaps'.split()
continuous=['pred_MAE','single_s','refine_s','end_to_end_s']+counts
matched=set(counts+['pred_MAE'])
recaps=[]
verified=0
def state(arm,i,sd):
 global verified
 rec,v=linked(arm,i,sd)
 r=rec['row'].copy()
 s=sample(i)
 r.update(panel=rows[i]['panel'],stratum=rows[i]['stratum'])
 assert r['N']==s.n and int(r['parent'])==int(rows[i]['parent'])
 if v:
  ob=pose(s,v['T'],v['R'],17)
  vals=rawscore(s,SimpleNamespace(**v),v['output'],ob)
  for k,val in vals.items():assert val==r[k],(arm,i,sd,k,val,r[k])
  verified+=1
 else:
  assert r['success']==r['physical']==0
  for k in counts+['pred_MAE','min_nonbond_A']:r[k]=None
 for k in binary:r[k]=int(r.get(k,0))
 if arm not in ARCH:
  tr=rec['steps'];sch=spec(arm)
  assert len(tr)==r['steps']
  if v:assert len(tr)==sch['terminal']-sch['start']
  prev=r['init']
  for step in tr:
   k=step['k']
   assert step['pre']==prev and step['reset_A']==0 and step['ortho_det_max']<.001 and step['local_error_A']<.002
   assert step['t']==sch['time'][k] and step['dt']==sch['dt'][k] and step['noise']==sch['noise'][k]
   assert step['native_frame']==rng(i,sd,k,'native_frame') and step['reverse']==rng(i,sd,k,'reverse')
   assert step['dT_bound_A']<=.2 and step['dR_bound_rad']<=.12
   if step['t']>.35 or arm=='R_ZERO':assert step['rep_max']==step['alpha']==0
   if arm in fixed and step['refresh']:assert edgehash(s,map(int,step['graph']))==r['locked_hash']
   prev=step['post']
  if v:
   assert prev==r['terminal']
   if arm in fixed:assert edgehash(s,v['output'])==r['locked_hash']
  def peak(k):return max((z[k] for z in tr),default=0)
  active=[q for q in tr if q['pairs_active']]
  recaps.append(dict(arm=arm,id=i,seed=sd,N=s.n,panel=r['panel'],status=r['status'],updates=len(tr),active_steps=len(active),active_pairs=sum(z['pairs_active'] for z in tr),hop3_pairs=sum(z['hop3_active'] for z in tr),near_zero=sum(z['near_zero'] for z in tr),limited_steps=sum(z['factor']<1 for z in tr),warnings=r['warnings'],max_translation_A=peak('dT_bound_A'),max_rotation_rad=peak('dR_bound_rad'),max_ortho_det=peak('ortho_det_max'),max_local_A=peak('local_error_A'),median_factor=float(np.median([z['factor'] for z in active])) if active else None,median_rms_ratio=float(np.median([z['rep_rms']/max(1e-8,z['native_rms']) for z in active])) if active else None))
 return r
def allocation(data):
 wall={}
 for folder in [O,H,DEV]:
  for r in map(json.loads,open(folder/'logs/performance.jsonl')):
   if r['panel'] not in ['first32','next96']:continue
   if ARCH.get(r['arm'],O)!=folder:continue
   key=(r['panel'],r['arm'])
   wall[key]=wall.get(key,0.)+r['wall_s']
 timings=[]
 for key,w in wall.items():
  panel,arm=key
  sub=[d[arm] for d in data if d[REF]['panel']==panel and arm in d]
  if not sub:continue
  denom=sum(r['pack_share_s'] for r in sub)
  for r in sub:r['elapsed']=r['pack_share_s']*w/denom
  timings.append(dict(panel=panel,arm=arm,n=len(sub),complete=sum(r['complete'] for r in sub),updates=sum(r['steps'] for r in sub),wall_s=w,origin=rel(ARCH.get(arm,O))))
 export(O/'checks/measured_waves.csv',timings)
def prepare(raw,win):
 out={}
 def add(name,base,suffix=None,trig=False):
  b=raw[base];u=raw.get(suffix)
  run=bool(u and b.get('eligible') and (not trig or not b['success']))
  adopt=bool(run and u['complete'] and (not trig or u['success'] or (u.get('min_nonbond_A') or 0)>(b.get('min_nonbond_A') or 0)))
  key=base if suffix is None or (trig and b.get('eligible') and not adopt) else suffix
  r=dict(raw[key])
  rwcost=u['elapsed'] if u and (not trig or run) else 0.
  r.update(report=name,main_arm=base,suffix_arm=suffix or '',selected=key,refined=int(run),adopt=int(adopt),single_s=b['elapsed'],refine_s=rwcost,end_to_end_s=b['elapsed']+rwcost,
    logical_steps=b['steps']+(u['steps'] if run else 0),logical_heads=b['heads']+(u['heads'] if run else 0))
  out[name]=r
 add('R_BASE',REF);add('R_ZERO',REF,'R_ZERO')
 add('R_W1',REF,'R_W1_'+win)
 add('R_W2_MAIN','R_W2_MAIN')
 add('R_W2','R_W2_MAIN','R_W2_RW')
 for suffix in ('_UNCOND','_TRIG'):
  add('P_ZERO'+suffix,NEW,NRW,suffix=='_TRIG')
  add('P_W1'+suffix,NEW,'P_W1_'+win,suffix=='_TRIG')
  add('P_W2'+suffix,'P_W2_MAIN','P_W2_RW',suffix=='_TRIG')
 add('P_BASE',NEW);add('P_W2_MAIN','P_W2_MAIN')
 return out
comparisons=[('R_ZERO','R_BASE'),('R_W1','R_BASE'),('R_W2','R_BASE'),('R_W1','R_ZERO'),('R_W2','R_ZERO'),('R_W2_MAIN','R_BASE'),('R_W2','R_W1'),('P_W2_MAIN','P_BASE')]
for tag in ('_UNCOND','_TRIG'):
 comparisons.extend((a+tag,b+tag) for a,b in [('P_W1','P_ZERO'),('P_W2','P_ZERO'),('P_W2','P_W1')])
def byscope(data):
 yield 'all',data
 for g in ['2-3','4-6','7+','first32','next96']:
  yield g,[d for d in data if g in [d['R_BASE']['stratum'],d['R_BASE']['panel']]]
def summary(data,scope):
 for a in data[0]:
  rr=[v[a] for v in data]
  sums={k:sum(r[k] for r in rr) for k in binary+['refined','adopt','logical_steps','logical_heads','complete']}
  sums.update({k+'_pct':100*sums[k]/len(rr) for k in binary})
  for k in continuous:
   vals=[r[k] for r in rr if r[k] is not None]
   sums[k]=sum(vals) if k!='pred_MAE' else np.mean(vals) if vals else None
   sums[k+'_n']=len(vals)
  yield dict(scope=scope,arm=a,parents=len(rr)//3,n=len(rr),**sums)
def contrast(data,scope,a,b,ps,sidefx,clash,met=None):
 # One sample per parent, three seeds. Respect incomplete matched measurements.
 left=[d[a] for d in data];right=[d[b] for d in data]
 assert all((l['parent'],l['seed'],l['id'])==(r['parent'],r['seed'],r['id']) for l,r in zip(left,right))
 n=len(left);ids=sorted({r['parent'] for r in left});assert n==3*len(ids)
 index=np.array([ids.index(r['parent']) for r in left]);assert (np.bincount(index)==3).all()
 info=dict(scope=scope,left=a,right=b,n=n,parents=len(ids))
 rng0=np.random.default_rng(81271)
 boot=rng0.integers(0,len(ids),(10000,len(ids)))
 weight=np.zeros((10000,len(ids)),dtype=float)
 np.add.at(weight,(np.arange(10000)[:,None],boot),1)
 keys=met or binary+continuous
 def matrix(rr):
  return np.array([[r[k] if k not in matched or r[k] is not None else np.nan for k in keys] for r in rr],float)
 x=matrix(left);y=matrix(right)
 good=np.isfinite(x)&np.isfinite(y)
 agg=np.zeros((len(ids),len(keys)));num=np.zeros_like(agg)
 np.add.at(agg,index,np.where(good,x-y,0));np.add.at(num,index,good)
 with np.errstate(invalid='ignore',divide='ignore'):draw=(weight@agg)/(weight@num)
 for j,k in enumerate(keys):
  valid=good[:,j];u=x[valid,j];v=y[valid,j]
  factor=100 if k in binary else 1
  lo,hi=np.nanpercentile(draw[:,j]*factor,[2.5,97.5]) if len(u) else (None,None)
  ps.append(dict(**info,metric=k,measured=len(u),left_sum=u.sum(),right_sum=v.sum(),increased=int((u>v).sum()),decreased=int((u<v).sum()),net=(u-v).sum(),delta_mean=float((u-v).mean()*factor) if len(u) else None,lo95=lo,hi95=hi,unit='pp' if k in binary else 'A' if k=='pred_MAE' else 's/plan' if k.endswith('_s') else 'events/observed'))
  if k in counts:
   sidefx.append(dict(**info,metric=k,both_outputs=len(u),left_events=u.sum(),right_events=v.sum(),added=np.maximum(u-v,0).sum(),removed=np.maximum(v-u,0).sum(),new_cases=int(((u>0)&(v==0)).sum()),cleared_cases=int(((u==0)&(v>0)).sum()),increased_cases=int((u>v).sum()),decreased_cases=int((u<v).sum())))
 for low,high in [(0.,.8),(.8,1.6)]:
  subset=[(l,r) for l,r in zip(left,right) if r.get('min_nonbond_A') is not None and low<=r['min_nonbond_A']<high]
  solved=[(l,r) for l,r in subset if l['ok_nonbond']]
  clash.append(dict(**info,low_A=low,high_A=high,baseline_cases=len(subset),resolved=len(solved),resolved_connected=sum(l['connected'] for l,r in solved),resolution_pct=100*len(solved)/len(subset) if subset else None,no_output=sum(not l['complete'] for l,r in subset),physical=sum(l['physical'] for l,r in subset),success=sum(l['success'] for l,r in subset),new_pocket_clash=sum(l['pocket_clashes']>0 and not r['pocket_clashes'] for l,r in solved)))

def main():
 guardfiles()
 for f,h in readj(O/'SAMPLER_LOCK.json').items():assert digest(O/f)==h
 gate=readj(O/'checks/selected.json')
 assert gate['protocol']==version
 win=gate['winner']
 c.archive=PREV;setup('cpu',False);activate('R_ZERO')
 data=[];witness=[];sets=Counter()
 for i in proto['first32']+proto['next96']:
  for sd in proto['seeds']:
   panel=rows[i]['panel']
   T,R=prior(i,sd,False)
   plan=arms if panel=='first32' else gate['next96']
   d={a:state(a,i,sd) for a in list(ARCH)+plan}
   for a,r in d.items():
    sets[(a,r['status'])]+=1
    base=NEW if a==NRW else None if a in [NEW,REF] or a.endswith('MAIN') else a[0]+'_W2_MAIN' if a.endswith('_RW') else NEW if a[0]=='P' else REF
    if not base:
     assert r['init']==hash_t(T,R)
     if a=='R_W2_MAIN' and r['complete']:
      assert json.loads(r['output']).keys()==json.loads(d[REF]['output']).keys()
    elif r['complete']:
     assert r['init']==d[base]['terminal']
     assert json.loads(r['output']).keys()==json.loads(d[base]['output']).keys()
     if a!=NRW:assert r['locked_checks']==9
   if i in proto['first32'] or i in proto['next96']:
    for main,pre in [('P_W2_MAIN',NEW),('R_W2_MAIN',REF)]:
     if not d[main]['complete']:continue
     step=next(j for j,x in enumerate(spec(main)['time']) if x<=.35)
     first=readj(loc(main,i,sd))['steps']
     archived=readj(ARCH[pre]/'samples'/pre/(pkey(i,sd)+'.json'))['steps']
     same=first[step]['pre']==archived[step]['pre']
     witness.append(dict(id=i,seed=sd,arm=main,k=step,t=first[step]['t'],same_pose_before_onset=int(same),no_prior_extra=int(all(v['rep_max']==0 for v in first[:step])),same_final_endpoints=int(json.loads(d[main]['output']).keys()==json.loads(d[pre]['output']).keys())))
   data.append(d)
  if len(data)%48==0:print('rescored',len(data),flush=True)
 assert len(data)==384
 allocation(data)
 full=[prepare(raw,win) for raw in data]
 for arm,expected in [('R_BASE',251),('P_BASE',225),('P_ZERO_UNCOND',244),('P_ZERO_TRIG',253)]:
  assert sum(z[arm]['success'] for z in full)==expected,arm
 export(O/'checks/onset.csv',witness)
 export(O/'checks/forces.csv',recaps)
 export(O/'checks/arm_status.csv',[dict(arm=a,status=b,n=n) for (a,b),n in sets.items()])
 export(O/'PER_TRAJECTORY_RESULTS.csv',[r for d in full for r in d.values()])
 report=[];ps=[];sidefx=[];clash=[];timing=[]
 for sc,sub in byscope(full):
  report.extend(summary(sub,sc))
  for a,b in comparisons:contrast(sub,sc,a,b,ps,sidefx,clash)
 # Matched gain comparison on the full first32. W2 versus W1_L separates early application.
 pilot=[d for d in data if d[NEW]['panel']=='first32']
 rawps=[]
 for x,y in [('P',NRW),('R','R_ZERO')]:
  for g in 'LMH':
   contrast(pilot,'first32',x+'_W1_'+g,y,rawps,[],[],binary+['pred_MAE']+counts)
  contrast(pilot,'first32',x+'_W2_RW',x+'_W1_L',rawps,[],[],binary+['pred_MAE']+counts)
 for r in report:
  timing.append({k:r[k] for k in ['arm','scope','n','single_s','refine_s','end_to_end_s','logical_steps','logical_heads','refined','adopt']})
 for name,values in [('SUMMARY',report),('PAIRED',ps),('SIDE_EFFECTS',sidefx),('CLASH_TRANSITIONS',clash),('PERFORMANCE',timing),('checks/stage1_contrasts',rawps)]:
  export(O/(name+'.csv'),values)
 result=dict(protocol=version,calibration=digest(O/'checks/calibration.json'),winner=win,planned=384,pairs=len(data),cpu_rescored=verified,new_attempts=len(recaps),new_updates=sum(r['updates'] for r in recaps),warnings=sum(r['warnings'] for r in recaps),maxima={k:max(r[k] for r in recaps) for k in ['max_rotation_rad','max_translation_A','max_local_A','max_ortho_det']},prefix_matches=sum(z['same_pose_before_onset'] for z in witness),prefix_n=len(witness))
 assert all(r['no_prior_extra'] for r in witness)
 print(result)
 dump(O/'checks/verification.json',result)
 progress('EVALUATED',**result)
if __name__=='__main__':main()

