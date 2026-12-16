from probe import *
from dual import field
from collections import Counter
def cpu():
 guardfiles();c.archive=PREV;activate('R_ZERO');setup('cpu',False)
 output=[];select=[];cal=[]
 for a in [REF,NEW,NRW]:
  seedset=set()
  for i in proto['first32']+proto['next96']:
   s=sample(i)
   for seed in proto['seeds']:
    T,R=prior(i,seed,False)
    rec,v=linked(a,i,seed)
    row=rec['row']
    if a!=NRW:assert hash_t(T,R)==row['init']
    if v:
     ob=pose(s,v['T'],v['R'],17)
     q=rawscore(s,SimpleNamespace(**v),v['output'],ob)
     for key,val in q.items():assert row[key]==val,(key,row.get(key),val)
     if a==REF:assert sorted(v['output'])==target_edges(s,reference()[str(i)])
     if a in [NEW,REF] and row['eligible'] and i in proto['first32']:
      if len(seedset)<8 and i not in seedset:
       cal.append([a,i,seed]);seedset.add(i)
      if row['nonbond_clashes']:
       h=build(s,v['output'])
       _,f,r,hops=field(s,h,v['T'],v['R'],1.,2.)
       ok=(hops>=3)&(r<1.6)
       if ok.any():
        j=int(r.masked_fill(~ok,torch.inf).argmin())
        select.append([float(r[j]),a,i,seed,j,int(hops[j])])
    output.append(dict(id=i,seed=seed,arm=a,N=s.n,panel=rows[i]['panel'],**{k:row.get(k,0) for k in ['status','connected','ok_nonbond','physical','success']}))
 choices=[]
 for r in sorted(select):
  if r[2] in [v[2] for v in choices]:continue
  choices.append(r)
  if len(choices)==2:break
 assert len(choices)==2
 print(choices)
 for r in choices:
  if r[1:4] not in cal:cal.append(r[1:4])
 stats={a:dict(Counter(r['status'] for r in output if r['arm']==a)) for a in ARCH}
 print(stats)
 export(O/'checks/baselines.csv',output)
 dump(O/'checks/cpu.json',dict(ok=True,protocol=version,choices=choices,calibration=cal,stats=stats))
@torch.no_grad()
def gpu():
 guardfiles()
 assert not (O/'checks/calibration.json').exists()
 proof=readj(O/'checks/cpu.json');assert proof['protocol']==version
 verify_gpu();activate('R_ZERO');c.archive=PREV;setup('cuda:0')
 assert not c.d.training and not c.dec.training
 tasks=[]
 for a,i,sd in proof['calibration']:
  t=init_task(i,sd,'R_ZERO' if a==REF else 'P_W1_L',True,True)
  t.gain=0.;t.cap=0.;t.fresh=True;t.capture_force=True
  tasks.append(t)
 tests=[];measures=[]
 for ix in range(0,len(tasks),4):
  group=tasks[ix:ix+4]
  for t,v in zip(group,predict(group,8)):
   refresh(t,v,8,False);assert not t.error
  res=instrument(group,8,{})
  for t,(T,R) in zip(group,res):
   t.plain=(T,R);measures.extend(t.measured.tolist())
   motion_log(t,8,T,R,G)
   t.trace.clear()
 assert np.isfinite(measures).all()
 qs=np.quantile(measures,[.1,.5,.75,.9,.95,.99])
 level=dict(zip('LMH',(qs[1]*np.array(proto['gain_multipliers'])).tolist()))
 info=dict(p10=qs[0],median=qs[1],p75=qs[2],cap=qs[3],p95=qs[4],p99=qs[5],alpha=level,real_atoms=len(measures),tasks=len(tasks),k=8)
 print(info);dump(O/'checks/force_distribution.json',info)
 # Closest two clashes selected on distance alone before viewing native motion.
 for r0,a,i,sd,j,hop in proof['choices']:
  t=next(t for t in tasks if t.i==i and t.seed==sd and t.arm==('R_ZERO' if a==REF else 'P_W1_L'))
  s=sample(i)
  # Recompute native comparator with the same batch (one graph) and noise.
  t.gain=0.;t.cap=qs[3]
  plain=instrument([t],8,{})[0]
  t.gain=level['M']
  out,f,r,hops=field(s,t.h,t.T,t.R,t.gain,t.cap)
  assert int((hops<=2).sum()) and not f[hops<=2].count_nonzero()
  assert len(t.h.dummy) and not out[t.h.m:].count_nonzero()
  assert norm(out.sum(0))<1e-4 and abs(float(r[j])-r0)<1e-6
  def distance(v):
   x=validate(s,*v)[0];return float(norm(x[s.ii[j]]-x[s.jj[j]]))
  dual=instrument([t],8,{})[0];motion_log(t,8,*dual,G)
  x,y=distance(plain),distance(dual)
  item=dict(arm=a,id=i,seed=sd,hop=hop,pair=[int(s.ii[j]),int(s.jj[j])],input_A=r0,native_A=x,combined_A=y,delta_vs_native_A=y-x,excluded=int((hops<=2).sum()),dummy=len(t.h.dummy),excluded_max=0.,dummy_max=0.,**t.rep)
  tests.append(item);print(item)
  dump(O/'checks/sign.json',tests)
  assert y>x and y>r0 and y-x>1e-6
 info.update(ok=True,sign_tests=tests,uuid=proto['allocation']['uuid'],protocol=version)
 dump(O/'checks/calibration.json',info)
 note(f'实原子力中位数 {qs[1]:.6f}，P90 {qs[3]:.6f}。两例真实碰撞符号测试通过。')
if __name__=='__main__':
 if sys.argv[1]=='cpu':cpu()
 else:gpu()

