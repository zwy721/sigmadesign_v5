"""Bounded controller. Decisions are made from development data only, never from the final lock."""
from metrics import *
from verify import engineering,feature_probe,gradient_probe
from data import prepare
import math

flow=O/'WORKFLOW.json'
initial={a:dict(family=a,stream='ctrl' if a=='CTRL' else 'full',rank=.2 if a=='RANK' else 0.,lr=.0001,retain=0.,short_bank=None) for a in ('CTRL','FULL','RANK')}
refresh_at=(3000,5000,7000,10000,13000,16000,18000,20000,23000,26000,28000)
def perf():
 fp=O/'logs/performance.jsonl'
 return [json.loads(v) for v in fp.read_text().splitlines() if v] if fp.exists() else []
def rates():
 data=perf()
 vals=[r for r in data if r.get('batch') and r['n']>=96]
 assert vals
 sample_rate=sum(r['wall_s'] for r in vals)/sum(r['n'] for r in vals)
 latest=[r['wall_s']/r['n'] for r in vals[-5:]]
 rate=max(sample_rate,float(np.mean(latest)))
 t=[r['wall_s']/r['n'] for r in data if r['group'].startswith('training_')]
 off=[r['wall_s'] for r in data if r['group'].startswith('offline_')]
 return dict(sample=rate,train=max(.12,float(np.mean(t[-4:])) if t else .65),offline=max(24.,float(np.mean(off[-4:])) if off else 65.))
def reserve():
 return max(3600,math.ceil(1.3*(rates()['sample']*9*len(ids_for('test'))+240)))
def limit():return deadline-reserve()
def totals():
 return {p.parent.name:readj(p)['step'] for p in (O/'models').glob('*/latest.json')}
def save(w,message):
 w['updated']=time.time()
 dump(flow,w);logdecision(message);print(message,flush=True)
def start_workflow():
 gate()
 source={f:digest(O/'code'/f) for f in ['night.py','learn.py','engine.py','roll.py','rematch.py','competition.py','verify.py','offline.py','metrics.py','streams.py','data.py']}
 lock(O/'TRAIN_LOCK.json',dict(version=version,sampler=digest_of_sampler(),initial=initial,refresh_at=list(refresh_at),code=source,entry=digest(O/'start.sh'),
   schedule='All 1000 parents exactly 4 observations/1k. Two visits at paired t, 2 observations each. CTRL 1/4 real middle replay and 3/4 marginal. Same-frame marginal seed1 paired with replay. For candidate two real priors per prior visit. Half replay from 256 rotating training parents only after promotion, or diagnostic repair if offline/online mismatch.',
   revisions='restart from C0. On development evidence: first resolve low rank coverage, else offline gain vs CTRL but online deterioration -> current replay; net hits lost and deletions -> +0.15 CE on C0-confident true edges only k>0; forgetting -> halve LR; isolated rank trade-off -> halve rank weight. One factor at a time. Control kept with identical streams. After one long family no second long candidate.',
   best='rank sum physical+success then physical then earlier and FULL on largest common nested panel. No 1k selection. No thresholds changed. New test C0 + CTRL + selected, no FIXED.'))
 if not flow.exists():
  save(dict(status='RUNNING',phase='prepare',recipes=initial,active=['FULL','RANK'],long_arm=None,exploration=False,
    n=64,expanded=False,repairs=[],history=[],refreshes={},target=3000,next_step=1000,test='NOT_RUN'),
    '三臂训练代码和计划规则冻结。CTRL、FULL、RANK 从同一训练历史 C0 重建各自的 AdamW。候选只有一条能越过 3k。')
 w=readj(flow)
 progress('resume' if totals() else 'preflight',status=w['status'],all_steps=totals(),final_test=w['test'],worker_pids=[],done=0,planned=0,eta_s=None)
 return w
def acquire():
 if not all((O/'samples'/d/'results.csv').exists() for d in ('mini_C0','dev0_C0','train_C0')):collect()
 setup_gpu()
 build_index('train_C0');build_index('mini_C0')
 if not (O/'checks/preflight_done.json').exists():
  e=engineering()
  assert readj(O/'checks/rank_domain.json')['source']==digest(O/'code/competition.py')
  for b in [1,2,3]:schedule_file(b,None)
  gradient_probe()
  feature_probe()
  checks=['features','gradient_cuda','rank_domain','engineering','regression_pass']
  lock(O/'checks/preflight_done.json',{k:digest(O/'checks'/(k+'.json')) for k in checks})
  logdecision(f"新 C0 训练采集 2000 条，构图失败 {e['failed_before']}→{e['failed_now']}。曾失败而现完成 {e['rescued']}，其中 success {e['rescued_success']}。其余终态变化 {e['other_terminal_changes']}。单列构图对照。特征重建及真实头部梯度通过。")
def budget(w,stage,updates=0,trajectories=0,off=0,overhead=0):
 r=rates()
 cost=math.ceil((updates*r['train']+trajectories*r['sample']+off*r['offline']+overhead)*1.12)
 check=dict(time=time.time(),stage=stage,estimate=cost,available=round(limit()-time.time()),reserve=reserve(),rates=r,trajectories=trajectories,updates=updates)
 with (O/'logs/budget.jsonl').open('a') as f:print(json.dumps(check),file=f)
 print('budget',check)
 if check['available']<cost:raise TimeoutError(f"{stage} 估计 {cost}s，可用于此阶段 {check['available']}s，末测预留 {check['reserve']}s")
def unrun(arms,step,n):
 return sum(len(ids)*len(seeds) for specs in specs_for(arms,step,n).values() for ids,seeds,name,*_ in specs if not (O/'samples'/name/'results.csv').exists())
def check_stage(w):
 first=w['next_step'];target=w['target']
 steps=list(range(first,target+1,1000))
 pending=sum(any(not path_for(a,t).with_suffix('.json').exists() for a in w['active']) for t in steps)
 calls=unrun(w['active'],target,w['n'] if target==3000 else 128)
 if first<=1000:calls+=unrun(w['active'],1000,32)
 for s in refresh_at:
  if first-1000<=s<target and s not in [q['step'] for q in w['refreshes'].values() if q['kind']=='scheduled']:calls+=256
 if target==3000 and w['recipes'][w['active'][0]]['short_bank'] and w['active'][0] not in w['refreshes']:calls+=256
 budget(w,'stage_to_'+str(target),pending*1000,calls,len(steps),75+24*len(steps))
def refresh(w,arm,step,kind,key):
 if key in w['refreshes']:
  info=w['refreshes'][key]
  assert info['sha']==digest(manifest_for(info['source']))
  return info['source']
 p=path_for(arm,step)
 assert digest(p)==readj(p.with_suffix('.json'))['sha'] and not (O/'STOP.json').exists()
 pop=sorted(ids_for('train'),key=lambda i:side(('fresh-16727',i)))
 j=len(w['refreshes'])
 ids=[pop[x%len(pop)] for x in range(j*256,j*256+256)]
 seeds=[proto['train_seeds'][j%2]]
 assert set(ids)<=set(ids_for('train'))
 tag=tag_for(arm,step);src=f'rotate{j:02d}_'+tag
 lock(O/'banks'/(src+'.json'),dict(arm=arm,step=step,ids=ids,seeds=seeds,sha=digest(p),kind=kind,sampler=digest_of_sampler(),version=version))
 if not (O/'samples'/src/'results.csv').exists():
  budget(w,'bank_'+src,trajectories=256,overhead=40)
  sweep([(ids,seeds,src,'DYNAMIC',tag,p,True)],limit())
 meta=build_index(src)
 w['refreshes'][key]=dict(source=src,arm=arm,step=step,kind=kind,sha=digest(manifest_for(src)),frames=meta['counts'])
 save(w,f'从 {arm} {step} 在训练父体轮换窗口生成 {len(ids)} 条真实轨迹。来源 {src}。替换一半轨迹配额，先验和参考加噪配额不变。')
 return src
def train_cycle(w):
 active=w['active'];step=w['next_step']
 assert not (O/'TEST_LOCK.json').exists()
 if step>w['target']:return
 scheduled=step>3000
 bank=None
 if scheduled:
  assert len(active)==1 and active[0]==w['long_arm']
  pivot=max(p for p in refresh_at if p<step)
  bank=refresh(w,active[0],pivot,'scheduled','scheduled_'+str(pivot))
 elif len(active)==1:
  origin=w['recipes'][active[0]]['short_bank']
  if origin:bank=refresh(w,origin[0],origin[1],'repair',active[0])
 arms=['CTRL']+active
 recipes={a:w['recipes'][a] for a in arms if not path_for(a,step).with_suffix('.json').exists()}
 if recipes:
  budget(w,'block_'+str(step),1000,unrun(active,step,32 if step==1000 else w['n'] if step==3000 else 128) if step==1000 or step==w['target'] else 0,1,35)
  train_block(recipes,step,bank,limit())
 if 'CTRL' not in recipes:
  # A correction never inherits another arm's gradients. Compare actual CTRL
  # sampling orders, even when a self-replay repair uses a separate bank.
  ctrl=saved(path_for('CTRL',step))
  expected=readj(ctrl['plans'][-1]['path'])['stream']
  actual,_=schedule_file(step//1000,bank)
  assert [x['ctrl'] for x in expected]==[x['ctrl'] for x in actual]
  del ctrl
 diagnose(active,step,limit())
 if step==1000:
  evaluate(active,step,32,limit())
  logdecision('1k 只验方向和可运行性，继续训练到 3k。')
 w['next_step']=step+1000
 dump(flow,w)
 progress('checkpoint_completed',all_steps=totals(),checkpoint=step,worker_pids=[],elapsed_s=0,eta_s=None)

def short_proposal(w,ev):
 names=w['active'];g=ev['gates']
 def value(a):
  v=ev['arms'][a]
  return (int(g[a]['clear']),v['success']+v['physical'],v['physical'],a=='FULL')
 eligible=[a for a in names if g[a]['clear'] or (g[a]['explore'] and not w['exploration'])]
 return max(eligible,key=value) if eligible and not w['long_arm'] else None
def rank_evidence(a,step):
 d=scores(a,step)
 ctrl=scores('CTRL',step)
 n=scores(a,step,'noise_all');c0=scores('C0',step,'noise_all')
 parts={k:scores(a,step,'real_'+k) for k in ('middle','late','terminal')}
 losses={k:v['delete_vs_C0']-v['recover_vs_C0'] for k,v in parts.items()}
 return dict(d=d,f1=100*(d['f1']-ctrl['f1']),noise=100*(n['f1']-c0['f1']),losses=losses)
def repair(w,ev):
 if len(w['repairs'])>=2:return False
 step=ev['step']
 def score(a):
  v=ev['arms'][a]
  return (v['success']+v['physical'],v['physical'],a=='RANK')
 eligible=[a for a in ev['candidates'] if ev['gates'][a]['safe']]
 if not eligible:return False
 arm=max(eligible,key=score)
 base=dict(w['recipes'][arm])
 val=rank_evidence(arm,step);d=val['d'];gate=ev['gates'][arm]
 net=d['recover_vs_C0']-d['delete_vs_C0']
 tried={v['factor'] for v in w['repairs']}
 message=f"{arm} {step}，同状态非初态 F1 相对 CTRL {val['f1']:+.3f} pp，补真/误删 {d['recover_vs_C0']}/{d['delete_vs_C0']}，分段净误删 {val['losses']}。参考加噪 F1 相对 C0 {val['noise']:+.3f} pp。闭环 physical/success 相对 CTRL {gate['physical_pp']:+.2f}/{gate['success_pp']:+.2f} pp。"
 if val['f1']>0 and min(gate['physical_pp'],gate['success_pp'])<0 and not base['short_bank'] and 'short_bank' not in tried:
  key,x='short_bank',[arm,step]
  why='同状态有改善但自身闭环有退化，怀疑状态分布偏移。仅以该检查点的训练集轨迹替换半数旧 replay，验证能否保留离线优势并恢复实际组装。'
 elif net<0 and not base['retain'] and 'retain' not in tried:
  key,x='retain',.15
  why='真边损失大于补回，怀疑保真压力不足。保留原 CE 和所有负例，仅加 0.15 倍正例保留 CE，限非初态上 C0 单键分数非负的可信真边。验证误删减少且不牺牲闭环。'
 elif base['rank'] and 'rank' not in tried and (val['f1']<0 or net<0):
  key,x='rank',.1
  why='竞争对有有效监督但恢复仍弱，怀疑局部排序与原 CE 冲突。只将排名权重减半，验证真边净恢复与实际几何。'
 elif 'lr' not in tried and (val['noise']<0 or net<0 or min(gate['physical_pp'],gate['success_pp'])<0):
  key,x='lr',.00005
  why='已有性能退化，检验较小更新能否保留 C0 判断。只将候选学习率减半，检查遗忘、保真与闭环。'
 else:
  logdecision(message+'缺少支持另一项单因素修正的证据。')
  return False
 base[key]=x
 name=base['family']+'_r'+str(1+len(w['repairs']))
 w['recipes'][name]=base
 w['repairs'].append(dict(arm=name,from_arm=arm,step=step,factor=key,value=x,evidence=message,reason=why))
 w.update(active=[name],next_step=1000,target=3000)
 save(w,message+why+f' 作为 {name} 从 C0 新建优化器，沿用已验证同流 CTRL。')
 return True
def gate_message(ev):
 for a,g in ev['gates'].items():
  x=ev['contrasts'][a+'-CTRL']
  logdecision(f"{a} 相对 CTRL，physical {g['physical_pp']:+.2f} pp，success {g['success_pp']:+.2f} pp，配对区间分别为 {x['physical']['ci']}、{x['success']['ci']}。安全 {g['safe']}，明确改善 {g['clear']}，探索 {g['explore']}，继续长训 {g['long']}。相邻机制变化 {g['mechanism']}。")
def decide_cycle(w):
 step=w['target'];arms=w['active'];n=w['n'] if step==3000 else 128
 budget(w,'paired_evaluation',trajectories=unrun(arms,step,n),overhead=35)
 ev=evaluate(arms,step,n,limit())
 path=str(O/'evaluation'/(eval_name(arms,step,n,False)+'.json'))
 if path not in w['history']:
  w['history'].append(path);gate_message(ev);dump(flow,w)
 if step==3000:
  if n==64 and not w['expanded'] and not any(g['clear'] for g in ev['gates'].values()) and any(g['plausible'] for g in ev['gates'].values()):
   w.update(n=128,expanded=True)
   save(w,'未出现明确改善且存在不确定方向。保留前 64 全部结果，只扩样这一次，加入预锁定的后 64。')
   return
  promote=short_proposal(w,ev)
  if promote:
   explore=not ev['gates'][promote]['clear']
   w.update(long_arm=promote,exploration=explore,target=10000,active=[promote],next_step=4000)
   save(w,f"{promote} 通过"+('一次性探索门槛，尚未证明获胜。' if explore else '明确改善投入门槛。')+'与同预算 CTRL 续训至 10k，启动前再核实预算。')
   return
 elif step in (10000,20000,30000):
  if step==30000:
   w.update(phase='seal',outcome='COMPLETED_SHORT_AND_LONG')
   save(w,'已达 30k 累计上限，不继续训练。');return
  if ev['gates'][arms[0]]['long']:
   w.update(target=step+10000,next_step=step+1000)
   save(w,f"{arms[0]} 在 {step} 达到继续标准，下一段上限 {step+10000}。");return
 if repair(w,ev):return
 w.update(phase='seal',outcome='STOPPED_AFTER_BOUNDED_REPAIR' if w['repairs'] else 'COMPLETED_SHORT_NO_PROMOTION')
 save(w,'没有满足下一阶段条件的可用路线。结束配方选择，冻结有效的新候选及其等步对照。')


def select_best(w):
 trials=[readj(p) for p in w['history']]
 if not trials:raise TimeoutError('没有已完成的 3k 共同评估')
 latest={}
 for t in trials:
  for arm in t['candidates']:
   if t['gates'][arm]['safe']:latest[arm,t['step']]=t
 if not latest:raise RuntimeError('no eligible safe candidate')
 n=min(t['n'] for t in latest.values())
 ranks=[]
 for (a,step),t in latest.items():
  if t['n']==n:z=t['arms'][a]
  else:
   group=specs_for([a],step,n)
   z=stats([v for v in data_for({a:group[a]},'train')[a] if v['N']>1])
  ranks.append(dict(arm=a,step=step,n=n,success=z['success'],physical=z['physical'],planned=z['planned'],combined=z['physical']+z['success']))
 ranks.sort(key=lambda q:(-q['combined'],-q['physical'],q['step'],not q['arm'].startswith('FULL'),q['arm']))
 return ranks
def seal(w):
 p=O/'TEST_LOCK.json'
 if not p.exists():
  ranks=select_best(w)
  a=ranks[0]['arm'];step=ranks[0]['step']
  files={k:readj(path_for(k,step).with_suffix('.json')) for k in ('CTRL',a)}
  for k,v in files.items():
   assert digest(v['path'])==v['sha']
   dump(O/'models'/k/'best.json',v)
  dump(O/'best.json',dict(paired=files,ranking=ranks))
  available=math.floor(((deadline-time.time())/1.3-240)/(9*rates()['sample']))
  n=min(len(ids_for('test')),max(0,available))
  if n<32:n=0
  lock(p,dict(locked=time.time(),version=version,training=digest(O/'TRAIN_LOCK.json'),sampler=digest_of_sampler(),selection=ranks[0],
       cfg=proto['config'],ids=test_members(n),seeds=proto['eval_seeds'],files=files,C0=digest(ck),rates=rates(),reason=w['outcome']))
  save(w,f'冻结 {a} {step} 和等步 CTRL，C0 作为绝对参照。按实测吞吐锁定新留出前 {n} 个父体，之后不调配方。')
 z=readj(p)
 assert z['version']==version and z['training']==digest(O/'TRAIN_LOCK.json') and z['sampler']==digest_of_sampler()
 for rec in z['files'].values():assert digest(rec['path'])==rec['sha']
 if z['ids']:
  w['test']='PARTIAL';dump(flow,w)
  if not (O/'test_manifest.csv').exists():prepare('test')
  lock(O/'test_source.json',dict(test=digest(O/'test_manifest.csv'),lock=digest(p)))
  progress('holdout',final_test='PARTIAL',all_steps=totals(),test_parents=len(z['ids']))
  evaluate([z['selection']['arm']],z['selection']['step'],len(z['ids']),deadline-120,True)
  w['test']='COMPLETE'
 w.update(status=w['outcome'],phase='finished')
 save(w,'新留出状态 '+w['test']+'。不再修改本轮方案。')
def execute():
 w=start_workflow()
 if w['phase']=='finished':return
 acquire()
 if w['phase']=='prepare':
  w.update(phase='train')
  save(w,'录入原生状态清单、缓存与梯度验收记录，开始同预算三臂短训。')
 try:
  while w['phase']=='train':
   assert not (O/'STOP.json').exists() and not (O/'TEST_LOCK.json').exists()
   if w['next_step']<=w['target']:
    check_stage(w)
    while w['next_step']<=w['target']:train_cycle(w)
   decide_cycle(w)
 except TimeoutError as exc:
  w.update(phase='seal',outcome='STOPPED_TIME_BUDGET')
  save(w,'停止新增训练，'+str(exc))
 if w['phase']=='seal':seal(w)
 progress('finished',status=w['status'],final_test=w['test'],all_steps=totals(),worker_pids=[],eta_s=0)
def main():
 try:execute()
 except BaseException as exc:
  code='STOPPED_TIME_BUDGET' if isinstance(exc,TimeoutError) else 'STOPPED_NUMERICAL_FAILURE' if (O/'STOP.json').exists() or isinstance(exc,FloatingPointError) else 'PAUSED_EXCEPTION'
  progress('stopped',status=code,reason=str(exc)[-600:],all_steps=totals(),worker_pids=[])
  with (O/'logs/interruption.log').open('a') as f:traceback.print_exc(file=f)
  raise
if __name__=='__main__':
 if sys.argv[1]=='test_step':
  setup_gpu();gradient_probe()
 else:main()

