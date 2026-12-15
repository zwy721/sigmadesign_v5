"""Denominators, contrasts and prospective compute gates."""
from offline import *
def stats(g):
 assert g
 ok=[x for x in g if x['status']=='ok']
 r=dict(planned=len(g),attempted=len(g),complete=len(ok),failed=len(g)-len(ok),unrun=0,
    parents=len(set(x['parent'] for x in g)),causes=dict(Counter(x['error'].split(':')[0] for x in g if x['status']!='ok')))
 for field in 'success valid connected all_atoms geometry absolute physical collision_ok region_ok warnings steps heads short long bad_length bad_direction nonbond_clashes hard_overlaps pocket_clashes escaped reference_success novel_success exact_sym exact_index last_success template_only_flip pred truth tp fp'.split():
  r[field]=sum(v.get(field,0) for v in g)
 r['fn']=r['truth']-r['tp']
 r['f1']=2*r['tp']/max(1,r['truth']+r['pred'])
 r['rate']=100*r['success']/r['planned']
 r['warning_traj']=sum(v['warnings']>0 for v in g)
 lengths=[d for v in ok for d in json.loads(v['bond_lengths_A'])]
 r['lengths_A']=dict(n=len(lengths),median=float(np.median(lengths)) if lengths else None,p95=float(np.percentile(lengths,95)) if lengths else None)
 for k in ('max_atom_jump','peak_radius','max_COM_jump'):
  r[k]=max((v[k] for v in g if k in v),default=None)
 return r
def compare(g,h):
 a=sorted(g,key=lambda x:(x['parent'],x['seed']));b=sorted(h,key=lambda x:(x['parent'],x['seed']))
 assert len(a)==len(b)
 assert all((x['id'],x['parent'],x['seed'],x['init'])==(y['id'],y['parent'],y['seed'],y['init']) for x,y in zip(a,b))
 groups=sorted({v['parent'] for v in a})
 ix=np.random.default_rng(81271).integers(len(groups),size=(10000,len(groups)))
 count=Counter(v['parent'] for v in a)
 den=np.array([count[p] for p in groups])[ix].sum(1)
 out={}
 for fld in ('success','absolute','physical','collision_ok','region_ok','geometry','connected','reference_success','novel_success','last_success'):
  d=Counter();wins=Counter();seeds=Counter();pairs=Counter()
  for x,y in zip(a,b):
   delta=int(x.get(fld,0))-int(y.get(fld,0));d[x['parent']]+=delta;seeds[x['seed']]+=delta;pairs[delta]+=1
   if delta>0:wins[x['parent']]+=1
  draws=100*np.array([d[p] for p in groups])[ix].sum(1)/den
  out[fld]=dict(win=pairs[1],loss=pairs[-1],tie=pairs[0],pp=100*sum(d.values())/len(a),parents_win=len(wins),parents_net_positive=sum(n>0 for n in d.values()),seed_delta=dict(seeds),ci=np.percentile(draws,[2.5,97.5]).tolist())
 return out
def summarize_groups(groups):
 multi={k:[v for v in g if v['N']>1] for k,g in groups.items()}
 single={k:[v for v in g if v['N']==1] for k,g in groups.items()}
 arm={k:stats(g) for k,g in multi.items()}
 singles={k:stats(g) for k,g in single.items() if g}
 contrasts={'B-A':compare(multi['B'],multi['A']),'B-C0':compare(multi['B'],multi['C0']),'A-C0':compare(multi['A'],multi['C0'])}
 if 'B_FIXED' in groups:
  contrasts['B-B_FIXED']=compare(multi['B'],multi['B_FIXED'])
  for a,b in zip(groups['B'],groups['B_FIXED'],strict=True):
   assert a['id']==b['id'] and a['seed']==b['seed'] and a['first']==b['first']
 by_seed={arm:{str(s):stats([x for x in vs if x['seed']==s]) for s in proto['eval_seeds']} for arm,vs in multi.items()}
 return dict(arms=arm,contrasts=contrasts,single=singles,seeds=by_seed)
def eligible(summary,offline,groups):
 base,a,b=[summary['arms'][k] for k in ['C0','A','B']]
 d=summary['contrasts']['B-A'];joint=d['success']
 chosen=offline['replay'];aa=chosen['A'];bb=chosen['B']
 def reasons(tag):
  bad=defaultdict(set)
  for v in groups[tag]:
   if v['status']!='ok':bad[v['error'].split(':')[0]].add(v['parent'])
  return bad
 fa,fb=reasons('A'),reasons('B')
 novel_systematic=any(not fa[k] and len(parents)>=3 for k,parents in fb.items())
 return dict(no_hard_error=not (O/'STOP.json').exists(),complete=all(v['complete']+v['failed']==v['planned'] and not v['unrun'] for v in (base,a,b)),
   joint_margin=joint['pp']>=3,versus_C0=b['success']>=base['success'],replay_f1=bb['f1']>=aa['f1'],
   replay_tp=bb['tp']>=aa['tp'],retain=bb['retain_vs_C0']>=aa['retain_vs_C0']-bb['truth']*.01 and bb['pred']>0,
   abs_bonds=d['absolute']['pp']>=-3,collision=d['collision_ok']['pp']>=-3,region=d['region_ok']['pp']>=-3,
   build=100*(b['failed']-a['failed'])/a['planned']<=3 and not novel_systematic,
   parents=joint['parents_win']>=3,seeds=sum(v>=0 for v in joint['seed_delta'].values())>=2)
def evaluate(recipe,step,n,until):
 name=code_for(recipe,'pair',step)
 dest=O/'evaluation'/f'{name}_{n}.json'
 if dest.exists():return readj(dest)
 spec=[];groups=defaultdict(list);arms={}
 for tag,ids in stages(n):
  for a in ('C0','A','B'):
   key=a if a=='C0' else code_for(recipe,a,step)
   ckpt=None if a=='C0' else path_for(recipe,a,step)
   sub=tag+'_'+key;arms[sub]=a
   spec.append((ids,proto['eval_seeds'],sub,'DYNAMIC',key,ckpt,a=='C0'))
 if time.time()>=until:raise TimeoutError('evaluation reserve')
 raw=sweep(spec,until)
 for k,data in raw.items():groups[arms[k]].extend(data)
 assert set(map(len,groups.values()))=={3*n}
 sums=summarize_groups(groups)
 dump(O/'evaluation'/f'{name}_{n}_online.json',sums)
 off=run_offline(recipe,step,n,until)
 check=eligible(sums,off,groups)
 rec=dict(recipe=recipe,step=step,n=n,online=sums,offline=off,checks=check,passed=all(check.values()),wall=time.time())
 dump(dest,rec)
 x=sums['contrasts']['B-A']['success']
 logdecision(f"{name} 开发 {n}，C0/A/B 成功 {[sums['arms'][a]['success'] for a in ('C0','A','B')]}，分母 {sums['arms']['A']['planned']}，B−A {x['pp']:+.2f} pp，父分子聚类区间 {x['ci']}。离线 F1 A/B {off['replay']['A']['f1']:.5f}/{off['replay']['B']['f1']:.5f}。未满足项 {[k for k,val in check.items() if not val]}。")
 return rec
def unclear(rec):
 joint=rec['online']['contrasts']['B-A']['success']
 delta=joint['pp']
 a,b=[rec['offline']['replay'][k] for k in ['A','B']]
 return (-3<=delta<3 or delta*(b['f1']-a['f1'])<0 or (delta>0 and (not rec['checks']['parents'] or not rec['checks']['seeds'])))
def corrective(rec,prev):
 # One causal variable at a time. Both branches restart from C0, new optimizers.
 r=rec['recipe'].copy();r['name']='r'+str(len(prev))
 dom=rec['offline']
 diff={k:dom[k]['B']['f1']-dom[k]['A']['f1'] for k in dom}
 joint=rec['online']['contrasts']['B-A']['success']
 evidence=f"开发 {rec['n']} 父分子，B−A 闭环 {joint['pp']:+.2f} pp，真实帧 F1 差 {diff['replay']:+.5f}，参考加噪 F1 差 {diff['noise']:+.5f}。"
 # Diagnose late-batch gradient pressure from the actual, pre-clip logs.
 curve=[json.loads(s) for s in (O/'models'/rec['recipe']['name']/'curve.jsonl').read_text().splitlines()]
 norms=np.asarray([x['B']['grad'] for x in curve])
 unstable=np.median(norms[-250:])>max(2*np.median(norms[:250]),10) or np.max(norms)>1e4
 b=dom['replay']['B'];c0=dom['replay']['C0']
 evidence+=f"B 的真实帧相对 C0 补真 {b['recover_vs_C0']}、误删 {b['delete_vs_C0']}，模板损失 {c0['template_loss']:.4f}→{b['template_loss']:.4f}。"
 if unstable and r['lr']==1.e-4:
  r['lr']/=2;why=f"未裁剪梯度最大值 {norms.max():.1f}，怀疑步幅过大。只将 A/B 头学习率减半，检查梯度和门槛。"
 elif r['ratio']==.5 and (diff['noise']<=-.01 or diff['replay']<0 or b['delete_vs_C0']>b['recover_vs_C0'] or r['shared']):
  r['ratio']=.25;why="检验高比例闭环替换是否造成纠错或保真损失。仅把 B 的真实帧从 50% 减至 25%，检查误删、参考加噪 F1 和原晋级门槛。"
 elif not r['shared']:
  r['shared']=True;why="头层更新后仍未同时满足离线和闭环门槛，检验冻结的共享表示是否限制迁移。只对 A/B 同时开放共享投影与注意力，学习率为头的 0.1 倍，检查 B−A 能否通过原门槛。"
 else:
  return None
 logdecision(evidence+why+f" 本轮配方 {r}，A/B 重新配对训练 3000 步。")
 return r
def checkpoint_record(rec):
 return {a:dict(path=str(path_for(rec['recipe'],a,rec['step'])),sha=digest(path_for(rec['recipe'],a,rec['step']))) for a in 'AB'}
def rank(rec):
 d=rec['online']['contrasts']['B-A'];b=rec['online']['arms']['B']
 return (int(rec['passed']),int(all(rec['checks'][k] for k in ['build','region','abs_bonds','collision'])),b['success'] if rec['passed'] else d['success']['pp'],d['success']['pp'] if rec['passed'] else b['success'],b['physical'],-rec['step'])
def choose_best(recs):
 best=max(recs,key=rank)
 dump(O/'best.json',dict(recipe=best['recipe'],step=best['step'],eligible=best['passed'],panel=best['n'],files=checkpoint_record(best)))
 return best
def elapsed_cost():
 logs=[json.loads(s) for s in (O/'logs/performance.jsonl').read_text().splitlines()]
 def estimate(tag,default):
  vals=[x for x in logs if x['group'].startswith(tag) and x['n']>0]
  return sum(x['wall_s'] for x in vals)/sum(x['n'] for x in vals) if vals else default
 return dict(sample=estimate('dev',estimate('train_C0',1.8)),training=estimate('training_',.45),offline=estimate('offline_',3.))
def locked_test(best):
 p=O/'TEST_LOCK.json'
 if not p.exists():
  rate=elapsed_cost()['sample']
  # 12 trajectories / parent, conservative throughput and room for export.
  n=min(256,max(0,int((deadline-time.time()-300)/(12*rate*1.25))))
  plan=dict(ids=ids_for('test',n),n=n,rate=rate,time=time.time(),recipe=best['recipe'],step=best['step'],checkpoints=checkpoint_record(best),protocol=version)
  lock(p,plan)
  logdecision(f"锁定最终配方 {best['recipe']['name']}、共同步数 {best['step']} 及双权重。实测速率 {rate:.3f} 秒/条，保留 25% 余量和 300 秒收尾，按封存顺序取前 {n} 个父分子。此后不再调参。")
 plan=readj(p)
 if not plan['ids']:raise TimeoutError('no test capacity')
 assert plan['checkpoints']==checkpoint_record(best)
 progress('test_locked',test_n=plan['n'],test_stage='LOCKED')
 from data import prepare
 if not (O/'test_manifest.csv').exists():prepare('test')
 spec=[]
 for a in ('C0','A','B','B_FIXED'):
  k=a[0];tag=a if a=='C0' else code_for(best['recipe'],k,best['step'])
  ckpt=None if a=='C0' else path_for(best['recipe'],k,best['step'])
  spec.append((plan['ids'],proto['eval_seeds'],'test_'+a,'FIXED' if a=='B_FIXED' else 'DYNAMIC',tag,ckpt,False))
 raw=sweep(spec,deadline-120,section='test')
 summary=summarize_groups({k.removeprefix('test_'):g for k,g in raw.items()})
 dump(O/'TEST_RESULTS.json',summary)
 logdecision('封存测试完成，保持测试前的决策。')
 return summary
