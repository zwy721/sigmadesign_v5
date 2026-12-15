"""One monotone workflow. The test lock is irreversible, including on resume."""
from metrics import *

flow=O/'WORKFLOW.json'
initial=dict(name='r0',lr=.0001,ratio=.5,shared=False)
def now():return time.time()
def totals():
 return {p.parent.name:readj(p)['step'] for p in (O/'models').glob('*/latest.json')}
def records():
 return sorted([readj(p) for p in (O/'evaluation').glob('*_pair_?????_[16]*.json') if 'online' not in p.name],key=lambda v:v['wall'])
def current_best():
 trials=records()
 if not trials:return None
 n=max(t['n'] for t in trials)
 return choose_best([t for t in trials if t['n']==n])
def limit():
 rates=elapsed_cost()
 # The training hard stop always leaves an hour. Start final evaluation
 # sooner if the measured online throughput requires it.
 return deadline-max(3600,rates['sample']*256*12*1.25+400)
def estimate(recipe,step,n):
 rates=elapsed_cost()
 updates=max(0,step-totals().get(recipe['name'],0))
 cost=updates*rates['training']
 online=offline=0
 for tag,ids in stages(n):
  for a in ('A','B','C0'):
   key=a if a=='C0' else code_for(recipe,a,step)
   root=O/'samples'/(tag+'_'+key)
   online+=sum(not (root/(pkey(i,seed)+'.json')).exists() for i in ids for seed in proto['eval_seeds'])
  root=O/'offline'/code_for(recipe,'pair',step)
  offline+=sum(not (root/(pkey(i,seed)+'.json')).exists() for i in ids for seed in proto['eval_seeds'])
 cost+=rates['sample']*online+rates['offline']*offline
 return dict(rates=rates,updates=updates,online=online,offline=offline,estimate=round(cost*1.18+135),space=round(limit()-now()))

def initialize():
 gate()
 lock(O/'TRAIN_LOCK.json',dict(protocol=version,sampler=digest(O/'SAMPLER.json'),
    code={f.name:digest(f) for f in (O/'code').glob('*.py') if f.name in ['learn.py','night.py','metrics.py','offline.py','evidence.py']},
    first=initial,entry=digest(O/'start.sh')))
 if not flow.exists():
  dump(flow,dict(recipes=[initial],n=64,target=3000,phase='short',history=[],expanded=False,no_gain=0))
 progress('verify',state='RUNNING',supervisor=os.getpid(),worker_pids=[],totals=totals(),test_stage='NOT_RUN',error='',done=0,planned=0,eta_s=None)
def save(w,reason):
 w['updated']=now()
 w['reason']=reason
 dump(flow,w);logdecision(reason);print(reason,flush=True)
def finish(w,code,why):
 w.update(phase='seal',outcome=code)
 save(w,why)
def track(w,rec):
 ref=(rec['recipe']['name'],rec['step'],rec['n'])
 if list(ref) not in w['history']:w['history'].append(list(ref))
 best=current_best()
 progress('scored',totals=totals(),best=[best['recipe']['name'],best['step']],worker_pids=[],eta_s=None)
 return best
def pending(w):
 r=w['recipes'][-1];s=w['target'];n=w['n']
 assert len(w['recipes'])<=3
 assert sum(v for k,v in totals().items() if k!=r['name'])+s<=30000
 dest=O/'evaluation'/f"{code_for(r,'pair',s)}_{n}.json"
 if dest.exists():return readj(dest)
 cost=estimate(r,s,n)
 print('planned block',r,s,n,cost,flush=True)
 if cost['space']<cost['estimate'] and w['phase']=='long':
  raise TimeoutError(f'long budget {cost}')
 if w['phase']=='short' and cost['estimate']+now()>deadline-3600:
  raise TimeoutError(f'short budget {cost}')
 # For essential short trials allow scaling the sealed prefix, never use the last hour.
 cutoff=(deadline-3600) if w['phase']=='short' else limit()
 if cost['updates']>0:
  gate()
  run_training(r,s,cutoff)
  assert totals()[r['name']]==s
  progress('trained',totals=totals(),worker_pids=[])
 return evaluate(r,s,n,cutoff)
def advance_workflow(w,rec):
 best=track(w,rec)
 r=rec['recipe'];step=rec['step'];n=rec['n']
 assert (r,step,n)==(w['recipes'][-1],w['target'],w['n'])
 if w['phase']=='short':
  assert step==3000
  if not rec['passed']:
   if not w['expanded'] and unclear(rec):
    assert n==64
    w.update(n=128,expanded=True)
    return save(w,'短测未达门槛且存在不确定性。按预案仅扩样这一次，保留首批 64 个父分子的全部结果，新增已锁定的后 64 个父分子，后续沿用 128。')
   if len(w['recipes'])>=3:
    return finish(w,'STOPPED_AFTER_BOUNDED_REPAIR','两次修正额度用尽，仍未通过门槛。停止追加训练。保存同预算诊断配对，保持封存测试为最后一次比较。')
   recipe=corrective(rec,w['recipes'])
   if recipe is None:
    return finish(w,'COMPLETED_SHORT_NO_PROMOTION','无证据支持尚未尝试的单一变量修正。拒绝晋级，仅保留已评价诊断配对。')
   w['recipes'].append(recipe)
   return save(w,f"拒绝 {r['name']} 长训。按以上证据执行修正 {len(w['recipes'])-1}，从共同 C0 新建优化器。")
  w['phase']='long';w['no_gain']=0
  logdecision(f"{r['name']} 通过全部预登记算力门槛。仅允许本配方同预算续训，短测结果仍需封存测试。")
 else:
  assert w['phase']=='long' and step in proto['long']
  before=[t for t in records() if t['n']==n and t['recipe']==r and t['step']<step and t['passed']]
  previous=max(before,key=rank)['online']['arms']['B']
  cur=rec['online']['arms']['B']
  weak=cur['success']<=previous['success'] and cur['physical']<previous['physical']
  w['no_gain']=w['no_gain']+1 if weak else 0
  if w['no_gain']>=2:
   return finish(w,'COMPLETED_SHORT_AND_LONG','连续两次预定评价完整成功无增益且物理组合指标恶化，按协议早停，保留此前最佳配对。')
 next_step=next((k for k in proto['long'] if k>step),None)
 spent=sum(v for k,v in totals().items() if k!=r['name'])
 if next_step is None or next_step+spent>30000:
  return finish(w,'COMPLETED_SHORT_AND_LONG',f'已完成 {step} 步及开发复测，较早的短训合计 {spent} 步。下一预定里程碑将超过总上限或已到终点。')
 w['target']=next_step
 return save(w,f"下一段目标累计 {next_step} 步，恢复完整 AdamW、RNG 和游标。当前最佳 {best['recipe']['name']} 的 {best['step']} 步。先按实测吞吐检查剩余时间。")
def finish_status(code,msg):
 t=totals();latest=readj(O/'latest.json') if (O/'latest.json').exists() else {}
 status='COMPLETE' if (O/'TEST_RESULTS.json').exists() else ('PARTIAL' if any((O/'samples').glob('test_*/*_*.json')) else 'NOT_RUN')
 progress('finished' if code.startswith('COMPLETED') else 'stopped',state=code,reason=msg,
   totals=t,cumulative_per_branch=sum(t.values()),steps={a:latest.get('step',0) for a in 'AB'},worker_pids=[],test_stage=status,eta_s=None,wall_s=round(now()-proto['start']))
 if flow.exists():
  w=readj(flow)
  if status=='COMPLETE':w['phase']='done';dump(flow,w)
def run():
 if (O/'TEST_RESULTS.json').exists():
  w=readj(flow)
  if w['phase']!='done':finish_status(w['outcome'],w['reason'])
  return
 if now()>=deadline-120:raise TimeoutError('absolute deadline')
 initialize()
 w=readj(flow)
 if not (O/'TEST_LOCK.json').exists() and w['phase']!='seal':
  collect()
  setup_gpu()
  from evidence import before_training
  before_training()
  while w['phase'] in ['short','long']:
   try:
    rec=pending(w)
    advance_workflow(w,rec)
   except TimeoutError as exc:
    finish(w,'STOPPED_TIME_BUDGET',f'剩余时间不足以安全完成下一训练/评价阶段，保留已验证的整对模型。{exc}')
 if (O/'TEST_LOCK.json').exists():
  t=readj(O/'TEST_LOCK.json');best=dict(recipe=t['recipe'],step=t['step'])
  assert w['phase']=='seal'
 else:best=current_best()
 if best:
  gate()
  locked_test(best)
 finish_status(w['outcome'],w['reason'])
def main():
 err=None
 try:run()
 except Exception as exc:
  err=traceback.format_exc()
  print(err,flush=True)
  p=O/'incidents'/f'supervisor_{time.time_ns()}.json'
  dump(p,dict(error=err,status=readj(O/'STATUS.json'),totals=totals()))
  code='STOPPED_TIME_BUDGET' if isinstance(exc,TimeoutError) else ('STOPPED_NUMERICAL_FAILURE' if (O/'STOP.json').exists() or isinstance(exc,(FloatingPointError,AssertionError)) or 'non-finite' in err or 'nonfinite' in err else 'BLOCKED_GPU_OR_PERMISSION')
  why=f"运行在 {readj(O/'STATUS.json')['stage']} 暂停。现场 {p.relative_to(O)}。{err.splitlines()[-1]}"
  logdecision(why);finish_status(code,why)
 finally:
  if (O/'code/summary.py').exists():
   try:
    from summary import report
    report()
   except Exception:print(traceback.format_exc(),flush=True)
 if err:sys.exit(1)
if __name__=='__main__':main()
