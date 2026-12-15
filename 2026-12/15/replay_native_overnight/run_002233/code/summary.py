"""Read-only roll-up of durable records. Does not grade an opened test mid-run."""
from data import *
import statistics,math
from collections import defaultdict
def opt(path,default=None):return readj(O/path) if (O/path).is_file() else default
def put(name,body):
 p=O/name
 t=p.with_suffix('.part'+str(os.getpid()))
 t.write_text(body.strip()+'\n');t.replace(p)
def cp(x):return '—' if x is None else f'{x:.3f}'
def ci(a):return f"[{a[0]:+.2f}, {a[1]:+.2f}]"
def paired(x):
 return f"{x['pp']:+.2f} 个百分点，95% 区间 {ci(x['ci'])}，独赢/独输 {x['win']}/{x['loss']}"
def describe(v):
 if v['ci'][0]>0:return '配对区间支持正向差异'
 if v['ci'][1]<0:return '配对区间支持负向差异'
 return '区间含零，方向证据不足'
def key(r):return f"{r['recipe']['name']} · {r['step']} 步 · 开发 {r['n']}"
def arm_counts(x):
 m=x['arms']
 return '，'.join(f"{a} {v['success']}/{v['planned']}（{v['rate']:.2f}%）" for a,v in m.items())
def flag(t):return '通过' if t else '未通过'
def inventory(P,state):
 rows=[];signals=[];warnings=[];catalog=[];maxima=defaultdict(dict)
 template_changes=[];by_arm=defaultdict(dict)
 for d in sorted((O/'samples').glob('*')):
  if not d.is_dir():continue
  group=d.name
  if group.startswith('test') and not (O/'TEST_RESULTS.json').exists() and state=='RUNNING':continue
  expected=2000 if group=='train_C0' else (opt('TEST_LOCK.json',dict(n=256))['n']*3 if group.startswith('test_') else 192)
  n=fail=war=success=steps=0
  for f in sorted(d.glob('[0-9]*_*.json')):
   data=readj(f);v=data['row']
   n+=1;fail+=v['status']!='ok';success+=v['success']
   war+=v['warnings'];steps+=v['steps']
   row=dict(group=group,**v)
   if group!='train_C0':rows.append(row)
   if group!='train_C0':by_arm[group][(v['id'],v['seed'])]=v
   for e in data['steps']:
    j=0 if e['k']<=3 else (1 if e['k']<=10 else 2)
    for field in P['calibration']['metrics']:
     old=maxima[group,j].get(field)
     if not old or e[field]>old[0]:maxima[group,j][field]=(e[field],v['id'],v['seed'],e['k'])
    if e['warnings']:
     warnings.append(dict(group=group,id=v['id'],seed=v['seed'],k=e['k'],prior_A=v['prior_max_A'],step_A=e['centroid_step_A'],
        atom_step_A=e['atom_step_A'],before_A=(v['prior_max_A'] if not e['k'] else data['steps'][e['k']-1]['max_radius_A']),after_A=e['max_radius_A'],end_A=v.get('max_radius_A'),status=v['status'],region=v.get('region_ok'),keys=','.join(e['warnings'])))
  catalog.append(dict(group=group,planned=expected,attempted=n,complete=n-fail,failed=fail,unrun=expected-n,warnings=war,NFE=steps,success=success))
 for (name,j),objs in maxima.items():
  for field,(height,i,sd,k) in objs.items():
   signals.append(dict(group=name,phase=j,metric=field,value_A=height,id=i,seed=sd,k=k))
 if rows:export(O/'PER_TRAJECTORY_RESULTS.csv',rows)
 if catalog:export(O/'PROGRESS_COUNTS.csv',catalog)
 if signals:export(O/'checks/phase_maxima.csv',signals)
 if warnings:export(O/'checks/warnings.csv',warnings)
 # Compare measured output geometries on identical raw atom endpoints.
 # Never use this restricted subset instead of the full denominator.
 for name,items in by_arm.items():
  if '_B_' not in name and name!='test_B':continue
  baselines=[name.replace('_B_','_A_')] if name!='test_B' else ['test_A','test_B_FIXED']
  for baseline in baselines:
   g=by_arm.get(baseline,{})
   for pair,b in items.items():
    if pair not in g:continue
    a=g[pair]
    if b['N']==1:continue
    on={k:b.get(k,0)-a.get(k,0) for k in ['success','physical','absolute','collision_ok','region_ok','last_success','template_only_flip']}
    both=b['status']==a['status']=='ok'
    equal=both and json.loads(b['output']).keys()==json.loads(a['output']).keys()
    both_changed=both and a['terminal']!=b['terminal']
    template_changes.append(dict(group=name,control=baseline,id=b['id'],parent=b['parent'],seed=b['seed'],
        both_finished=int(both),same_output_endpoints=int(equal),changed_position_hash=int(both_changed),
        same_templates=int(equal and b['output']==a['output']),**on))
 if template_changes:export(O/'checks/paired_readout.csv',template_changes)
 return catalog,warnings,template_changes

def summary_files(recs,test):
 rows=[];contrasts=[];seeds=[];off=[]
 for trial in recs+([None] if test else []):
  name=key(trial) if trial else 'sealed'
  data=trial['online'] if trial else test
  for label,arms in [('multi',data['arms']),('single',data['single'])]:
   for a,v in arms.items():
    rows.append(dict(group=name,scope=label,model=a,**{k:item for k,item in v.items() if type(item)!=dict},**v['lengths_A'],causes=json.dumps(v['causes'])))
  for a,ss in data['seeds'].items():
   for sd,v in ss.items():seeds.append(dict(group=name,model=a,seed=sd,**{k:item for k,item in v.items() if type(item)!=dict}))
  for c,ms in data['contrasts'].items():
   for m,x in ms.items():
    contrasts.append(dict(group=name,contrast=c,measure=m,low=x['ci'][0],high=x['ci'][1],**{k:y for k,y in x.items() if k not in ['ci','seed_delta']},seeds=json.dumps(x['seed_delta'])))
  if trial:
   for d,models in trial['offline'].items():
    for a in ['C0','A','B']:off.append(dict(group=name,domain=d,model=a,**models[a]))
 for f,g in [('SUMMARY.csv',rows),('PAIRED.csv',contrasts),('BY_SEED.csv',seeds),('OFFLINE.csv',off)]:
  if g:export(O/f,g)

def online_lines(data):
 text=['','|组|计划/尝试/完成/异常/未跑|联合成功|实原子|有效|连通|含模板几何|绝对键长|无碰撞|区域|物理组合|参考/新拓扑成功|',
       '|---|---|---|---|---|---|---|---|---|---|---|---|']
 for k,x in data['arms'].items():
  text.append(f"|{k}|{x['planned']}/{x['attempted']}/{x['complete']}/{x['failed']}/{x['unrun']}|{x['success']} ({x['rate']:.2f}%)|{x['all_atoms']}|{x['valid']}|{x['connected']}|{x['geometry']}|{x['absolute']}|{x['collision_ok']}|{x['region_ok']}|{x['physical']}|{x['reference_success']}/{x['novel_success']}|")
 text+=['','|组|实际键长中位/P95 Å|过短/过长键|原索引 F1|对称恢复|末运动图成功|同端点换模板翻转|位移告警轨迹|',
             '|---|---|---|---|---|---|---|---|']
 for k,x in data['arms'].items():
  z=x['lengths_A']
  text.append(f"|{k}|{cp(z['median'])}/{cp(z['p95'])}|{x['short']}/{x['long']}|{x['f1']:.4f}|{x['exact_sym']}|{x['last_success']}|{x['template_only_flip']}|{x['warning_traj']}|")
 text+=['','|配对差|联合百分点 [95%]|独赢/输|物理组合百分点 [95%]|绝对键长/碰撞/区域差 pp|按种子成功净增|',
         '|---|---|---|---|---|---|']
 for k,group in data['contrasts'].items():
  d=group['success'];g=group['physical'];s=' / '.join(str(d['seed_delta'][v]) for v in sorted(d['seed_delta'],key=int))
  text.append(f"|{k}|{d['pp']:+.2f} {ci(d['ci'])}|{d['win']}/{d['loss']}|{g['pp']:+.2f} {ci(g['ci'])}|{group['absolute']['pp']:+.2f}/{group['collision_ok']['pp']:+.2f}/{group['region_ok']['pp']:+.2f}|{s}|")
 if data['single']:text+=['','单片段另列于 SUMMARY.csv，不参与主比较。']
 return text
def offline_lines(rec):
 out=['','|同状态评估|模型|可用/缺帧|边 P/R/F1|完整恢复|相对 C0 补真/移错/误删真/新增错|非空合法解|命中全部参考模板支持|模板 CE|',
 '|---|---|---|---|---|---|---|---|---|']
 for name in ('replay','noise'):
  y=rec['offline'][name]
  for k in ('C0','A','B'):
   x=y[k]
   out.append(f"|{name}|{k}|{x['n']}/{x['missing']}|{x['precision']:.4f}/{x['recall']:.4f}/{x['f1']:.4f}|{x['exact']}|{x['recover_vs_C0']}/{x['remove_vs_C0']}/{x['delete_vs_C0']}/{x['extra_fp_vs_C0']}|{x['compatible']}|{x['full_reference_templates']}|{cp(x['template_loss'])}|")
  a=y['A'];b=y['B']
  out.append(f"|B−A|{name}|边 F1 差 pp|{(b['f1']-a['f1'])*100:+.2f} {ci(y['B-A_ci_pp'])}|—|—|—|—|—|")
 out+=['','以刷新前的旧运动图为起点，C0 真实帧上分别统计补真、移错、误删真、新增错。']
 for k in ('C0','A','B'):
  x=rec['offline']['replay'][k]
  out.append(f"- {k} 为 {x['corrected']}、{x['removed']}、{x['lost']}、{x['new_fp']}。")
 return out
def trajectory_status(rollup):
 text=['','|任务|计划|已保存轨迹|完成|构图失败|未保存|NFE|告警步|','|---|---|---|---|---|---|---|---|']
 for r in rollup:
  text.append('|'+'|'.join(str(r[k]) for k in ['group','planned','attempted','complete','failed','unrun','NFE','warnings'])+'|')
 return text
def training_curves():
 rows=[]
 for p in sorted((O/'models').glob('*/curve.jsonl')):
  # Interrupted unsaved tails can be repeated on resume. Preserve raw file and use
  # the most recent complete metric row per step in derived curves.
  log={}
  for line in p.read_text().splitlines():
   try:x=json.loads(line)
   except json.JSONDecodeError:continue
   log[x['step']]=x
  for step,x in sorted(log.items()):
   for a in 'AB':
    vals=x[a]
    rows.append(dict(model=p.parent.name,arm=a,step=step,utc=x['utc'],micro=x['micro'],**{k:vals[k] for k in ['total','bond','template','grad']}))
 if rows:export(O/'TRAINING_CURVES.csv',rows)
 return rows

def report():
 p=opt('PROTOCOL.json');state=opt('STATUS.json');phase=state['state']
 w=opt('WORKFLOW.json',{});H=opt('STOP.json')
 checks=opt('checks/regression_pass.json');guards=opt('GEOMETRY_GUARDS.json')
 passed=opt('checks/replay_join.json')
 test=opt('TEST_RESULTS.json');frozen=opt('TEST_LOCK.json')
 records=sorted([readj(a) for a in (O/'evaluation').glob('r*_pair_?????_[16]*.json') if 'online' not in a.name],key=lambda r:r['wall'])
 choice=opt('best.json')
 best=next((r for r in records if choice and r['recipe']==choice['recipe'] and r['n']==choice['panel'] and r['step']==choice['step']),None)
 latest=opt('latest.json')
 costs={d.parent.name:readj(d)['step'] for d in sorted((O/'models').glob('*/latest.json'))}
 actual=sum(costs.values())
 cum='，'.join(f"{k} 各 {v} 步" for k,v in costs.items()) or '尚无已保存优化步'
 active=phase=='RUNNING'
 plan=frozen['n'] if frozen else 256
 catalogue,alerts,toggles=inventory(p,phase)
 summary_files(records,test)
 curves=training_curves()
 training=next((r for r in catalogue if r['group']=='train_C0'),None)
 pace=[json.loads(t) for t in (O/'logs/performance.jsonl').read_text().splitlines()] if (O/'logs/performance.jsonl').exists() else []
 lid=opt('checks/regression.json')
 milestones=any(x>3000 for x in costs.values())
 line1=f"{'已进入长训' if milestones else '未进入长训'}。{cum}，每支已保存累计 {actual} 步。"
 if active:line1+=f" 当前阶段 {state['stage']}，记录进度 {state.get('done',0)}/{state.get('planned',0)}，最近上报 {state.get('steps',{})}。"
 elif state.get('reason'):line1+=' '+state['reason']
 if best and not best['passed']:line1+=' 诊断配对未满足 '+ '、'.join(k for k,v in best['checks'].items() if not v)+'。'
 if H:line2=f"已触发严重保护，k={H['step']}，{H['model']}。现场 {H['path']}。{H['reason'].splitlines()[-1]}。"
 else:line2=f"迄今未复现超出严重门槛的远移。已写入轨迹中有 {len(alerts)} 个告警步，分开统计初始高噪声和晚期区域失败。"
 line2+=' 旧事件缺少同路径、同种子和首个异常步的完整现场，根因未确认。没有用坐标修正消除异常。'
 if best:
  r=best['offline']['replay'];q=best['online']
  line3='开发诊断 '+key(best)+'。C0/A/B 在同一真实帧上的 F1 为 '+' / '.join(f"{r[k]['f1']:.4f}" for k in ('C0','A','B'))+'。开发联合成功为 '+arm_counts(q)+'。物理组合 B−A '+paired(q['contrasts']['B-A']['physical'])+'。'
 else:line3='尚无完成两层评价的 C0/A/B 配对。'
 if test:
  d=test['contrasts']['B-B_FIXED']['success']
  line3+=' 最终留出为 '+arm_counts(test)+'。B−A '+paired(test['contrasts']['B-A']['success'])+'，'+describe(test['contrasts']['B-A']['success'])+'。'
  line4='同一 B 的 DYNAMIC−FIXED 为 '+paired(d)+'。'+describe(d)+'。'
 else:line4=f"同一 B 的 DYNAMIC 与 FIXED 尚无完整留出对照。最终测试状态 {state.get('test_stage','NOT_RUN')}。"
 line5='没有完整验证的候选，保留 C0。'
 recommended=False
 if best:
  line5=key(best)+'。完整路径及散列见 best.json。'
  if not best['passed']:line5+='仅作为失败诊断保留，不推荐替换 C0。'
  elif not test:line5+='开发达到算力门槛，封存结果未完整，不能推荐替换。'
  else:
   d=test['contrasts']['B-A'];c=test['contrasts']['B-C0']
   recommended=d['success']['ci'][0]>0 and c['success']['pp']>=0 and d['physical']['pp']>0 and all(d[k]['pp']>=-3 for k in ('region_ok','collision_ok','absolute'))
   line5+=('推荐把该 B 作为下一轮候选，仍需跨骨架复核。' if recommended else '留出证据尚不足以同时确认相对 A 的组装收益、相对 C0 的保真和实际几何改善。建议保留 C0。')
 line6='；'.join([f"{key(r)}，B−A {r['online']['contrasts']['B-A']['success']['pp']:+.2f} pp，门槛{flag(r['passed'])}" for r in records]) or '尚无已判定短测。'
 line6=line6.replace('；','。')
 # Quantified narrative below documents this exact sealed run. Never reuse it in a fresh run.
 same_run=(digest(O/'PROTOCOL.json')=='63b4bc79543b860c5bcba6fac1ea11f6d80a332cfb3c18fe8020a992ac0b115c')
 attribution=opt('checks/attribution.json') if same_run and test and digest(O/'TEST_RESULTS.json')=='d75ca447416bf4ff10d85295bfdddffb6d10b92d35293d84974b244b3d6201d0' else None
 if test and attribution and phase=='STOPPED_AFTER_BOUNDED_REPAIR':
  line1='**未进入长训。** 三个配方各自从同一 C0 重新开始，每次 A、B 各训 3000 步，每支累计消耗 9000 步。最高开发配对差只有 +1.04 个百分点，未达 +3，且三个 B 均低于 C0。扩样一次、修正两次后按协议停止。'
  line2='**未复现严重运动异常，旧事件根因未确认。** 全部非回归轨迹有 71 个告警步。最大质心单步为 20.35 Å，发生在开发 r1 的 B，样本 131714、种子 46703、k=0。最远质心半径从 10.81 降到 10.03 Å。另有正常数值范围内的晚期逃逸，按失败保留。没有改动坐标、积分或阈值。'
  line3='**真实回放监督的收益证据不足。** 所选 r2 的开发同帧 F1 按 C0/A/B 为 0.3487/0.3444/0.3436，开发联合成功为 166/142/146，各 384 条。留出联合成功为 305/291/308，各 768 条。B−A 为 '+paired(test['contrasts']['B-A']['success'])+'。去掉模板目标和方向判定后，物理组合由 A 的 352 条变为 B 的 349 条。'
  line4='**持续刷新未显示明确额外收益。** 同一 B 的 DYNAMIC 308/768，FIXED 306/768。差值 '+paired(test['contrasts']['B-B_FIXED']['success'])+'。固定组仅换末态模板净增 43 条，未产生额外位姿更新。'
  line5='**保留 C0。** r2 的 3000 步配对按开发规则入选留出诊断，B 为 25% 回放并开放共享层。该配对只用于诊断。best.json 的 eligible 为 false，无新模型获准替换 C0。'
  line6='**三次尝试都未晋级。** 在同一批 128 个开发父分子上，r0 使用 50% 回放，仅训头，B−A 为 −1.30 个百分点。r1 只降至 25%，差值 +0.52。r2 保持 25%，只在两支同时以 1e-5 开放共享层，差值 +1.04。三次配对区间均含零。'
 lines=['# 已知片段组装中的真实闭环状态监督' , '',f"**{phase}**　{state['clock']}　运行目录 {O.name}",'']
 for j,l in enumerate([line1,line2,line3,line4,line5,line6],1):lines.extend([f'{j}. '+l,''])
 lines+=['## 比较范围','',
 '保持片段身份、数量、核心局部几何、r7.2-port-repaired、原生 SigmaDock EMA 和解码规则。C0 是已有训练历史的 base_D，step_000000 表示联合阶段起点。A 仅用参考加噪，B 首轮以一半同时间的真实 C0 刷新前状态替换参考加噪。每步两父分子、每父两观察。即使闭环预测错误，监督仍为参考跨片段边和 rms-soft-ce-v1。未对 rollout 反传。任务限定为已知片段组装。','',
 '从原训练路线的父分子池中按无手性 Murcko 骨架隔离本轮训练、开发和测试，分别 1000、128、256 个，每父取一个复合物，不按 N 筛选。开发首批 64，至多扩一次。旧面板只用于接口回归。C0 可能在历史训练见过本轮样本，留出保证只针对本轮追加训练。训练种子 15511、37003，评估种子按 14317、28109、46703 排列。当前工作区无法读取 Git HEAD，代码逐文件散列见 PROTOCOL.json、SAMPLER.json 和 TRAIN_LOCK.json。原发布提交只作参照。']
 if training:
  files=[f for f in (O/'samples/train_C0').glob('[0-9]*_*.json')]
  coverage=listed(O/'coverage.csv') if (O/'coverage.csv').exists() else None
  lines+=['',f"训练采集已有 {training['attempted']}/2000 条记录，{training['complete']} 条运行完毕，{training['failed']} 条构图失败。"]
  if coverage:lines+=['',f"真实有效帧 {sum(int(v['frames']) for v in coverage)}/16000。至少一帧的父分子 {sum(int(v['frames'])>0 for v in coverage)}/1000。A/B 使用同一可用帧索引，未捏造中断之后的帧。各阶段覆盖见 coverage.csv。"]
 if (O/'checks/training_integrity.json').exists():
  for z in opt('checks/training_integrity.json'):
   lines+=['',f"配方 {z['model']} 的已核验配对为 {z['pair_steps']} 步，各有 {z['all_per_arm']} 份观察，其中 {z['shared_observations']} 份输入共享。每父选取 {z['min_visits']}–{z['max_visits']} 次。两支参数更新计数相同，连接头 {z['pair_steps']} 步，模板参数 {z['pair_steps']-len(z['template_skip'])} 步。无多选模板损失的步骤为 {z['template_skip']}。"]
 if same_run and training and training['attempted']==2000:
  lines+=['','另有数值有限的晚期外移。训练采集 1936 条完成轨迹中，67 条区域失败，35 条同时断图。最远一例 193535/37003 含十个片段，k=4 最大半径达 14.10 Å，k=6 起暂定图持续分两部分，k=16 达 17.82 Å，末步质心最大增量只有 0.014 Å。旋转矩阵误差低于 0.000004。按区域和连通失败处理。该实例提供外移与断图共现证据，无法确定因果方向。']
 if (O/'checks/step1954.json').exists():lines+=['','第 1954 步两个样本各只有一个合法选项。原损失跳过单选模板监督，连接头照常更新。详见 checks/step1954.json。']
 for part in ('train','dev','test'):
  path=O/('test_manifest.csv' if part=='test' else 'train_manifest.csv')
  if path.exists() and (part!='test' or test):
   g=[x for x in listed(path) if x['split']==part]
   if not g:continue
   size=[int(x['N']) for x in g]
   lines+=['',f"{part} 清单有 {len(g)} 个父分子，N={min(size)}–{max(size)}，低秩 {sum(int(x['low_rank']) for x in g)}，含单原子片段 {sum(int(x['mono']) for x in g)}。真边 {sum(int(x['truth']) for x in g)} 条，候选不支持 {sum(int(x['unreachable']) for x in g)} 条。缺失真边进入评价分母，不生成负标签。"]
 lines+=['','## 远移防护与回放协议','',
 f"10 个旧复合物，两个种子、两条原生路径的 {checks['jobs']} 条回归中，{checks['completed']} 条完成，{checks['jobs']-checks['completed']} 条构图异常。共 {checks['events']} 次刚体更新。相同后端与批次的首四个任务双路径逐步对照原 move.advance，结果一致。初始化哈希与旧面板相同，换批次后 {checks['cross_batch_changes']} 条终态哈希不同。此前另一条引入边界的实验记录的平移分量累计值不能作为本路径的单步位移证据。", '',
 '原生尺度 2.7 Å，初态 sample_ref。时间网格 18 点、17 次反向更新，刷新 k=0,2,…,16。独立重算 R3 Euler，核对 body 顺序、实原子与端口、SO(3) 正交和行列式、局部几何及每步随机流。单纯刷新前后实原子位置和 R/T 完全相同。逐步检查伪力和更新是否有限。校准时严重阈值受预登记上限约束，初期质心严重阈值取 22 Å 上限，未放宽。任何阶段同一质心连续三步在警戒半径外向外移动、累计超过 4 Å 也暂停。','',
 '|k|校准步|最大质心步长 P99|质心步告警/严重|原子步告警/严重|质心半径告警/严重|原子半径告警/严重|','|---|---|---|---|---|---|---|']
 for z in guards['stages']:
  vals='|'.join(f"{z['warning'][a]:.2f}/{z['severe'][a]:.2f}" for a in p['calibration']['metrics'])
  lines.append(f"|{z['k'][0]}–{z['k'][1]}|{z['samples']}|{z['p99']['centroid_step_A']:.2f}|{vals}|")
 if alerts:
  sample0=next((a for a in alerts if a['id']==104674 and a['seed']==15511),alerts[0])
  lines+=['',f"例如 {sample0['group']}，{sample0['id']}/{sample0['seed']}，k={sample0['k']} 的最大质心步长 {sample0['step_A']:.3f} Å，最远半径从 {sample0['before_A']:.3f} 到 {sample0['after_A']:.3f} Å。完整告警见 checks/warnings.csv。"]
 if passed:lines+=['',f"同批缓存再编码检查覆盖 {len(passed['samples'])} 个真实前向状态。最大标量特征误差 {max(v['max_error'] for v in passed['samples']):.3g}，参考加噪编码与原钩子的最大误差 {max(v['noise_hook_delta'] for v in passed['samples']):.3g}，均复现原暂定图。"]
 if H:lines+=['','严重异常现场见 STOP.json 与 incidents/，未自动解锁。']
 lines+=['','## 终点评价和数据口径','',
 '统一 k=17 自由读出 decoder_D，阈值 0.5，冲突搜索 4096 节点、每输入 32768。无 MMFF、额外势能、边界、重嵌入或坐标修复。多片段完整成功要求实原子齐全、合法连通、刚体与几何、碰撞、区域均通过。绝对键长要求非空且全部跨片段键在 1.10–2.00 Å。含模板几何另要求目标误差 ≤0.35 Å、可辨识方向余弦 ≥0.35。无碰撞要求跨片段硬重叠、非键、口袋最短距离分别 ≥1.10、1.60、1.50 Å。区域要求每个质心在 R+1 Å 内、每片段与至少一口袋原子相距 ≤5 Å。','',
 '物理组合用绝对键长取代含模板几何，其余条件相同。它仍取决于输出端点。末运动图与自由终读对同一套坐标评分。同端点换模板导致的成功翻转不计为运动改善。原索引边微平均 F1 包括不可达真边和异常的漏报。完整图用全图一致对称映射，非参考且通过者单列。失败保留在计划分母。父分子整簇重采样 10000 次，随机种子 81271，所报区间均为配对差的百分位区间。']
 lines+=['','## 开发与有限修正','',
  '晋级要求闭环 B−A 至少 +3 个百分点且 B 不低于 C0，至少三个父分子出现独赢、至少两个种子差非负。真实帧微平均 F1、真边命中数不低于 A，且保留 C0 真边不比 A 少超过真边总数的 1%。绝对键长、无碰撞、区域通过率各自下降不超过 3 个百分点，构图异常增幅不超过 3 个百分点，无新系统性失败或严重运动异常。详细定义与门槛逐项记录在 PROTOCOL.json 和 evaluation/。']
 if not records:lines+=['等待两层配对评价完成。']
 for rec in records:
  a=rec['recipe']
  bad=[k for k,v in rec['checks'].items() if not v]
  lines+=['',f"### {key(rec)}",'',f"真实帧占 B 的 {100*a['ratio']:.0f}%，头学习率 {a['lr']:.1g}，共享层{'一并训练，学习率为头的 0.1 倍' if a['shared'] else '冻结'}。晋级门槛{flag(rec['passed'])}。未满足项 {'、'.join(bad) or '无'}。"]
  lines+=online_lines(rec['online'])+offline_lines(rec)
 if attribution:
  lines+=['','### 选择和停止依据','',
   'r0 首批 64 个父分子上，真实帧 F1 略升而闭环 −3.125 个百分点，方向矛盾触发一次扩样。扩至 128 后，B 相对 C0 补回 273 条真边，误删 391 条，参考加噪 F1 也低于 A。因此 r1 只减少回放比例。误删降至 330 条，仍高于补回的 256 条，碰撞通过数比 A 少 12 条。r2 只检验共享表示适配，物理门槛通过，但补真 283 条、误删 366 条，同帧 F1 和完整成功仍不足。','',
   '没有达到晋级条件的配对。协议先按几何和构图门槛筛选诊断配对，再按 B−A 排序。因此选 r2 进入留出诊断。单看 B 的开发联合成功次数，最高为 r1 的 155 条，低于 C0 的 166 条。所有检查点均保留，未依据留出表现重新选择。']
 lines+=['','离线按可用帧计算，同一帧三个模型严格共享坐标、时间和候选。表中补真与误删真用同帧 C0 终读为参照，另列刷新前旧运动图口径。模板 CE 按有有效多选标签的帧平均。兼容统计要求有非空合法组合，命中参考模板支持还要求原索引边完整且所选项均在有效参考支持内。','',
 '## 最终一次留出测试','']
 if test:
  lines+=[f"按冻结顺序评价 {plan}/256 个父分子。所有选择均在解封前完成。FIXED 与 DYNAMIC 的 B 共用起点、首次预测、终态解码。"]
  lines+=online_lines(test)
  if attribution:
   from final_evidence import findings
   lines+=findings(attribution)
  lines+=['','### 留出测试的同端点配对与完整分母']
  for base in ['test_A','test_B_FIXED']:
   pairs=[t for t in toggles if t['group']=='test_B' and t['control']==base]
   equal=[t for t in pairs if t['same_output_endpoints']]
   lines+=['',f"相对 {base}，终读端点相同且双方完成的配对为 {len(equal)}/{len(pairs)}，其中联合成功净增 {sum(t['success'] for t in equal):+d}，物理组合净增 {sum(t['physical'] for t in equal):+d}。这是结果分层，不能用于替代完整配对差或单独识别因果。"]
  v=test['contrasts']['B-A']
  lines+=['',f"训练方式的联合差为 {paired(v['success'])}，{describe(v['success'])}。去除目标模板判定后的物理组合差为 {paired(v['physical'])}，{describe(v['physical'])}。"]
 else:lines+=[f"状态 {state.get('test_stage','NOT_RUN')}。{'锁定 '+str(plan)+' 个父分子。' if frozen else '尚未解封。'}没有完整的四组比较。"]
 lines+=['','## 运行与证据','',
 '实际运行于物理 GPU 7，进程内 cuda:0，A100-SXM4-80GB，MIG 关闭。常规采样 4 个常驻进程、每批上限 4。训练为同 GPU 上逐步配对的两个独立优化器。采样按同批次顺序，预测路径和真实连接标签分离。诊断父分子不计入新测试。']
 if pace:
  for kind,prefix in [('训练帧采集','train_C0'),('成对优化','training_'),('闭环开发','dev'),('同帧评价','offline_'),('留出评价','test_')]:
   g=[x for x in pace if x['group'].startswith(prefix)]
   if g:
    n=sum(x['n'] for x in g);total=sum(x['wall_s'] for x in g)
    lines+=['',f"{kind}记录 {n} 个任务单元，阶段内累计 {total/60:.2f} 分钟，平均 {total/n:.3f} 秒/单元。优化按双支同步步、离线按轨迹包、其余按轨迹。阶段内耗时不含所有启动和准备，实际墙钟 {(state['updated']-p['start'])/60:.1f} 分钟。"]
 if (O/'checks/chemistry_failures.csv').exists():
  z=listed(O/'checks/chemistry_failures.csv')
  lines+=['',f"已有 {len(z)} 个构图失败按原预测图复核，其中 {sum(int(v['aromatic'])>0 for v in z)} 个在组装 sanitize 后出现芳香跨片段键。切回片段时出现的原生构图错误保留，未改策略。"]
 if attribution:
  proof=opt('checks/evaluation_integrity.json')
  repeated=opt('checks/A_repeat.json')
  lines+=['',f"核对 {attribution['checked_input_and_label_pairs']} 组输入与标签散列，父分子和骨架均无组间交叉。按旧面板的 canonical SHA256 前 20 位核对，重合 {attribution['old_shared']} 个父分子。封存测试逐条核对 {proof['verified_start_rows']} 份初始化、{proof['steps']} 个实际运动步，以及两个 B 组 {proof['B_first_conditions_and_two_step_pairs']} 对首次条件和可执行前两步。r0 与 r1 的 A 模型张量最大差 {repeated['maxdiff']}，{repeated['identical_trajectories']}/384 条开发轨迹逐步相同。证据见 checks/evaluation_integrity.json 与 checks/A_repeat.json。"]
  lines+=['',f"不含小型回归，共尝试 {sum(x['attempted'] for x in catalogue)} 条轨迹，完成 {sum(x['complete'] for x in catalogue)} 条，共 {sum(x['NFE'] for x in catalogue)} 次原生更新。下表按实际运行目录计数，开发 C0 的同一批轨迹在多次配对时复用。"]
 lines+=trajectory_status(catalogue)
 if H:lines+=['','表内为已落盘任务数。硬故障的首批中断任务见 STOP.json，不作为正常完成轨迹。']
 lines+=['','每条轨迹及每步数值在 samples/，训练采集结果单列在 samples/train_C0/results.csv，开发和测试见 PER_TRAJECTORY_RESULTS.csv。对照表见 SUMMARY.csv、PAIRED.csv、OFFLINE.csv 和 BY_SEED.csv。按时间的决策记录见 DECISIONS.md。模型路径由 best.json 和 latest.json 索引。']
 if H:next_step='先从首个异常的同批现场回放，逐项核对尺度、积分、构图及预测变化。未定位前暂停训练。'
 elif not test:next_step='保留锁定协议，只有在时间和安全检查允许的条件下完成尚缺的配对评价。'
 elif recommended:next_step='在额外的独立骨架面板只复核这一对同预算检查点和物理组合指标，检验当前收益能否重复。'
 elif best and best['offline']['replay']['B']['f1']>best['offline']['replay']['A']['f1']:
  next_step='仅在开发集固定一批出现补真边的早期状态，从完全相同位姿各执行一次原生更新，比较新旧图在同一端点上的实测键长与碰撞变化，定位离线收益是否传递到运动。'
 else:next_step='在开发集按首次错边发生时间分组，固定同一几何与候选，检查参考端点的原始分数和模板支持集，区分表示不足与不可表示。'
 if attribution and phase=='STOPPED_AFTER_BOUNDED_REPAIR':
  next_step='只在已保存的开发集 k=2 和 k=6 状态上复查 r2 的 A/B。固定候选和位姿，按真边记录单键与 NoBond 的 logit 差、越过 0.5 的情况和解码前后去留。若 B 少命中的真边在解码前已降到阈值以下，优先定位早期打分。若分数通过但被丢弃，则检查竞争边与联合模板冲突。无需训练或再次打开测试集。'
 lines+=['','## 最小下一步','',next_step]
 put('REPORT_ZH.md','\n'.join(lines))
 put('NEXT_STEP.md','# 最小下一步\n\n'+line5+'\n\n'+next_step)
 print('report',phase,len(records),'test',bool(test),len(alerts),'warnings')
if __name__=='__main__':report()
