from review_io import *
from collections import Counter
from itertools import chain
names={ORIG:'ORIG',TREE:'TREE',OPEN:'OPEN',OT:'OPEN_TRIG',OU:'OPEN_UNCOND',TT:'TREE_RW_TRIG',BASELINE:'M2_BASE',ZERO:'M2_ZERO_UNCOND',ZU:'M2_ZERO_TRIG',W:'M2_W1_UNCOND',FINAL:'M2_W1_TRIG',DENSE:'M2_W1_TRIG_DENSE'}
label={'official':'官方','holdout':'留出','dev':'开发'}
scopes={'strict':'官方双未见','unseen':'官方父体未见','seen':'官方父体命中','all':'全部多片段','singles':'单片段','2-3':'N = 2–3','4-6':'N = 4–6','7+':'N ≥ 7'}
def allrows(name):
 return list(chain.from_iterable(listed(ROOT/p/(name+'.csv')) for p in panels))
def load():
 global s,d,t,ev,hops,regions
 s={(r['dataset'],r['scope'],r['arm']):r for r in allrows('SUMMARY')+listed(ROOT/'checks/dev_summary.csv')}
 d={(r['dataset'],r['scope'],r['left'],r['right'],r['metric']):r for r in allrows('PAIRED')}
 t={(r['dataset'],r['panel'],r['arm']):r for r in allrows('PERFORMANCE')}
 ev={(r['dataset'],r['scope'],r['arm']):r for r in allrows('EVENTS')}
 hops={(r['dataset'],r['scope'],r['arm'],r['subset']):r for r in allrows('HOP_RESIDUALS')}
 regions={(r['dataset'],r['scope'],r['left'],r['right']):r for r in allrows('REGION')}
def table(labels,rows):
 return '\n'.join(['| '+' | '.join(map(str,row))+' |' for row in [labels,['---']*len(labels),*rows]])
def pct(r,k='success',ci=False):
 n=r['complexes' if k=='pass3' else 'n']
 v=f"{r[k]}/{n} · {float(r[k+'_pct']):.1f}%"
 if ci:v+=f" [{float(r[k+'_lo95']):.1f}, {float(r[k+'_hi95']):.1f}]"
 return v
def delta(p,sc,a,b,k='success',wl=True):
 r=d[p,sc,a,b,k];u=f"{r['win']} / {r['loss']} · " if wl else ''
 return u+f"{float(r['delta_pp']):+.2f} [{float(r['lo95']):.2f}, {float(r['hi95']):.2f}]"
def timer(p,a,g='test'):
 if p=='dev':
  r=s['dev','all',a];return ('估 ' if r['estimated']=='1' else '')+f"{float(r['seconds']):.2f}"
 r=t[p,g,a]
 if r['wall_s']:return f"{float(r['wall_s']):.2f}"
 if r['estimate_s']:return f"估 {float(r['estimate_s']):.2f}"
 return '未单测'
def perf(p,a=FINAL):return float(t[p,'test',a]['relative_pct'])
def summary():
 text=[];add=text.append
 a=s['official','all',FINAL];b=s['holdout','all',FINAL];c=s['holdout','all',ORIG]
 add('# SigmaDesign v5 组会汇报｜冻结权重下的已知片段组装')
 add('**核心结果**　官方 219 条多片段轨迹中，完整通过由 96 条增至 161 条，提升 29.68 个百分点，配对 95% 区间为 [20.55, 39.11]。每个复合物允许三个种子时，41/73 提升至 62/73。终版在官方面板多用 30.69 秒，增幅 12.01%。')
 add(f"留出集完整通过从 {pct(c)} 提高到 {pct(b)}，配对变化为 {delta('holdout','all',FINAL,ORIG,wl=False)} 个百分点。该面板检验冻结配方在开发集之外的稳定性。严格双未见只有 17 个官方复合物，终版与历史 OPEN_TRIG 都通过 26/51，尚无额外泛化增益的证据。")
 add('## 1　数据的用途与边界')
 add('1. **128 开发父体，384 条**。静态库规则和开发消融来自 `run_205327` 及前序归档。只引用封存数据。ORIG、TREE 和 OPEN 可追溯至 `run_234134`、`run_214725` 和 `run_152556`。\n2. **256 留出父体，768 条**。与 128 开发父体无交叉，未参与 OPEN、M2 或 W1 的开发、选档。此前 `run_131425` 已在这里评价 TREE 和回退精修。按训练日志核查，256 个父体全部命中早期 C0 训练，盲测的范围限于这次配方。\n3. **官方 CrossDocked2020 的 100 个复合物**。先前 `run_160847` 已开封一次。更早的 FIXED/DYNAMIC 验证也重合 74 例。本轮按原样本复核，全部参数在推理前锁定，零训练、零测试集调参。双未见只相对于 C0 的 8,358 个父体和 4,644 个去手性 Murcko 骨架，未审计 SigmaDock 预训练重合。')
 add('官方 73 个多片段复合物来自 69 个规范父体，另报 4 个单片段。原库不支持 23 例，其中 13 例缺核心编号，10 例缺孤立变体。样本按封存清单固定，未依据生成结果剔除。主指标分母为 219 和 768。三个种子固定为 14317、28109、46703。')
 add('## 2　冻结的推理路径')
 add('先用 M2 取代历史模板。静态审计识别出 622 次映射新引入的 1–3 自碰撞，跨 127 个 body。这个数字统计映射记录，不能换算成失败轨迹数。独立副本应用 `templates_fix.patch` 后与 `templates_fixed.py` 逐字节一致。重建的 3,578 个 body、19,227 个方向与历史干净缓存 SHA256 一致。')
 add('OLD18_TREE_OPEN 以无环树解码，通过 Tree DP 联合匹配模板并守卫封闭死端，末次读出阈值为 0。18 个时间点对应 17 次更新。精修固定首遍原子端点，用 T15_ORIGNOISE 从 k=8、t≈0.1488 走到 k=17，保留原尾噪。W1 仅用于后缀。hop=3 截断 2.2 Å，hop≥4 截断 2.6 Å，跳过 hop≤2。α=0.12724007666110992，力上限 0.978546142578125，单步额外平移和旋转上限为 0.20 Å 和 0.12 rad。')
 add('UNCOND 对所有合格连通首遍做精修。TRIG 只精修其中自检失败的轨迹，精修成功或最小非键距离严格增大才采用。主读数取真实稀疏 W1 后缀。ZERO_TRIG 由全精修逐条筛选。W1 同时保留从密集批筛出的 DENSE 结果用于检查重组批次误差。')
 add('**自检含义**　多片段 physical 要求图合法连通、刚体有效、每条连接长 1.10–2.00 Å、跨片段非键距离 ≥1.60 Å、跨片段原子距离 ≥1.10 Å、蛋白距离 ≥1.50 Å，且口袋区域合格。success 再要求连接长度相对模板目标误差 ≤0.35 Å，适用端点方向余弦 ≥0.35。Pass@3 按复合物统计三个种子中至少一次 success=1。所有判定均不需要参考答案，不能据此推断真实结构恢复率、亲和力或活性。')
 add('## 3　三套面板的消融总表')
 add('各列给出通过数、分母和比例。ORIG、TREE、OPEN 分别简写历史 OLD18 方案。所有 M2 行都使用 OPEN。终版为 M2_W1_TRIG。耗时为整个多片段面板的秒数，估值带“估”。留出集历史没有 OPEN 两组，TREE_RW_TRIG 单列。')
 out=[]
 for p in ['dev','holdout','official']:
  seq=[ORIG,TREE]+([TT] if p=='holdout' else [])+[OPEN,OT,BASELINE]+([ZU] if p!='holdout' else [])+([W] if p!='dev' else [])+[FINAL]
  for arm in seq:
   r=s.get((p,'all',arm));nm=names[arm];nm='**'+nm+'**' if arm==FINAL else nm
   out.append([label[p],nm]+([pct(r,k) for k in ('physical','success','pass3')]+[timer(p,arm)] if r else ['—','—','—','无归档']))
 add(table(['面板','方案','physical','success','Pass@3','秒'],out))
 add('![消融路径](figures/fig1_ablation_ladder.png)')
 add('## 4　官方复核分四个面板')
 add('双未见是父体未见的子集。父体未见与父体命中相加得到全部多片段。单项率后的方括号为 95% 区间。按排序后的规范父体有放回抽样 10,000 次，种子 81271，带回该父体全部复合物与三个种子，同一抽样内计算配对差，取 2.5% 和 97.5% 分位。区间未作多重检验校正。')
 for sc in ['strict','unseen','all','seen']:
  r=s['official',sc,FINAL]
  add(f"### {scopes[sc]} · {r['complexes']} 个复合物 · {r['parents']} 个父体 · {r['n']} 条")
  out=[]
  for arm in oldarms('official')+tarms('official')[:-1]:
   v=s['official',sc,arm]
   out.append([names[arm]]+[pct(v,k,True) for k in ['physical','success','pass3']])
  add(table(['方案','physical · % [95% CI]','success · % [95% CI]','Pass@3 · % [95% CI]'],out))
  add(table(['终版相对','Δ physical · pp','Δ success · pp','Δ Pass@3 · pp'],[[names[ref]]+[delta('official',sc,FINAL,ref,k,False) for k in ['physical','success','pass3']] for ref in [ORIG,OT,BASELINE,ZU,W]]))
 add('**如何读这组差异**　官方全量相对 OPEN_TRIG 完整通过 29 赢 11 输，净增 18 条。Pass@3 仅净增 1 个复合物，区间跨零。双未见相对 OPEN_TRIG 完整通过 4 赢 4 输，physical 减少 1 条，Pass@3 从 12/17 到 11/17。严格子集尚不能支持终版优于历史最强触发组。')
 add('**分步贡献**　同一官方面板上，OPEN 到 M2_BASE 完整通过 128 → 142，再经 ZERO_TRIG 达到 157，加入 W1 达到 161。W1 相对 ZERO_TRIG 为 5 赢 1 输，净增 4 条，区间下界为零。旧模板的 OPEN_TRIG 为 143。首遍连通数从 OPEN 的 194 降至 M2 的 193。')
 add('### 单片段单列')
 out=[]
 for arm in oldarms('official')+tarms('official')[:-1]:
  v=s['official','singles',arm];out.append([names[arm],v['connected'],v['region_ok'],v['physical'],pct(v),pct(v,'pass3'),timer('official',arm,'singles')])
 add(table(['方案','连通','区域','physical 原值','success','Pass@3','秒'],out))
 add('单片段没有跨片段边。冻结评分器的 physical、ok_target、ok_direction 需要非空选边，原值为 0，展示时视为不适用。success 仍按其余有效条件计算，未修改评分器。终版这里无需执行后缀。')
 add('## 5　按片段数看留出复核')
 add('![分层](figures/fig2_stratified_by_N.png)')
 add('下表按 N 分层。单元格为终版通过数与比例、相对 ORIG 的配对差及 95% 区间，差值以百分点计。每个分层的 Pass@3 分母是该层复合物数。与 TREE_RW_TRIG、M2_BASE、W1_UNCOND 的完整对照收在 [配对附表](PAIRED_ZH.md)。')
 for sc in ['all','2-3','4-6','7+']:
  r=s['holdout',sc,FINAL]
  add(f"### {scopes[sc]} · {r['n']} 条")
  add(table(['指标','ORIG','TREE','TREE_RW_TRIG','M2_BASE','W1_UNCOND','终版','Δ 对 ORIG · pp'],[[k]+[pct(s['holdout',sc,arm],k) for arm in [ORIG,TREE,TT,BASELINE,W,FINAL]]+[delta('holdout',sc,FINAL,ORIG,k,False)] for k in ['connected','ok_nonbond','ok_protein','region_ok','physical','success','pass3']]))
 add('留出集相对历史 TREE_RW_TRIG，终版完整通过 114 赢 38 输，净增 76 条，配对提高 9.90 个百分点 [6.64, 13.15]。Pass@3 从 194/256 到 216/256。该比较同时改变 OPEN、M2 和 W1，不能把全部增益归入 W1。')
 add('## 6　真实计时与区域检查')
 add('![实测耗时](figures/fig4_speed_vs_accuracy.png)')
 add('物理 GPU 0 为 NVIDIA A100-SXM4-80GB，UUID 为 `GPU-97064dc3-a6e1-49aa-a982-c64211930d9f`。两次启动前分别核查。四个常驻进程，最多每批四条，FP32，关闭 TF32 与自动混合精度。统一使用预加载模型后的同步墙钟计时。首遍加独立执行的稀疏后缀，包含筛选与采用判定，排除模型冷启动、并行对照组和离线 SDF 导出。每个方案单次计时，无法估计耗时差的显著性。')
 out=[]
 for p in panels:
  r=s[p,'all',FINAL];clock=t[p,'test',FINAL]
  out.append([label[p],timer(p,ORIG),timer(p,BASELINE),r['trigger'],r['adopt'],f"{float(clock['new_suffix_s']):.2f}",timer(p,FINAL),f"{perf(p):.2f}%",timer(p,W)])
 add(table(['面板','ORIG 秒','首遍秒','触发','采用','稀疏秒','总秒','相对 ORIG','W1 全精修秒'],out))
 add('官方独立稀疏执行比 W1 全精修节省 94.05 秒，较 ORIG 多用 12.01%。历史 OPEN_TRIG 的 296.62 秒来自分摊估算，不参与实测前沿。两个面板的 ORIG 来自不同批次，横向只比较各自的相对值。原开封协议的历史判定维持原样。')
 add('**区域口径一**　在两组均有坐标的轨迹上，按质心半径和各片段距蛋白最近距离判定。每个片段的质心半径不得超过原口袋半径加 1 Å，且至少一个原子到口袋 ≤5 Å。可用坐标包含断连首遍。表中前者减后者，半径和最近距离均先在每条轨迹内取片段最大值。')
 add('**区域口径二**　全分母将断连或无输出统一记 0。最后两列按前者 / 后者计数。UNCOND 在断连时没有后缀坐标，TRIG 保留首遍坐标。')
 out=[]
 for p in panels:
  seq=[(FINAL,ORIG),(FINAL,BASELINE),(W,BASELINE),(FINAL,W)]
  if p=='official':seq+=[(OU,ORIG),(FINAL,OT),(ZU,BASELINE),(W,ZERO),(FINAL,ZU)]
  for l,r in seq:
   v=regions[p,'all',l,r]
   def interval(k,l,h):return f"{float(v[k]):+.3f} [{float(v[l]):+.3f}, {float(v[h]):+.3f}]"
   out.append([label[p],names[l]+' − '+names[r],v['common'],v['raw_win']+' / '+v['raw_loss'],interval('raw_pp','raw_lo95','raw_hi95'),interval('mean_radius_delta','radius_lo','radius_hi'),interval('mean_nearest_delta','nearest_lo','nearest_hi'),v['left_missing']+' / '+v['right_missing'],v['left_region_full']+' / '+v['right_region_full']])
 add(table(['面板','方案对','共同坐标','赢 / 输','Δ 通过 pp','Δ 半径 Å','Δ 最近距离 Å','缺坐标','全分母通过'],out))
 v=regions['holdout','all',FINAL,BASELINE]
 add(f"官方终版相对首遍没有新增越界，也没有挽回越界。最大质心半径均值增加 0.036 Å，区间高于零，最近距离指标平均下降 0.018 Å。W1 相对零排斥 TRIG 的半径差约 +0.007 Å，区间含零。留出集相对首遍区域判定 {v['raw_win']} 赢 {v['raw_loss']} 输，平均半径变化 {float(v['mean_radius_delta']):+.3f} Å。两个面板都出现小幅平均向外变化。留出集区域通过从 712 降到 710，配对差区间包含零。官方在同一精修口径下单加 W1 未观察到额外越界。")
 add('## 7　残余失败账本')
 add('![失败拆解](figures/fig3_failure_funnel.png)')
 add('每条失败按下表顺序只计一次。hop=2 与更远碰撞共存时先计 hop=2。计数后的两项比例分别以失败数和全量轨迹数为分母。')
 labels={'disconnected':'断连','no_output':'其他缺输出','geometry_only':'已达 physical，仅方向或目标失败','hop2':'hop=2，含混合碰撞','hop3plus':'仅 hop≥3 非键碰撞','protein':'蛋白碰撞','overlap':'硬重叠','absolute_length':'连接绝对长度','region':'区域','other':'其余'}
 failures={(r['dataset'],r['category']):r for r in allrows('FAILURES') if r['scope']=='all' and r['arm']==FINAL}
 out=[]
 for reason,nm in labels.items():
  v=[failures[p,reason] for p in panels]
  if not any(int(q['count']) for q in v):continue
  out.append([nm]+[f"{q['count']} · {float(q['pct_failed']):.2f}% · {float(q['pct_all']):.2f}%" for q in v])
 add(table(['互斥主因']+[f"{label[p]} {failures[p,'disconnected']['failed']} 条失败 · 占失败 / 占全量" for p in panels],out))
 for p in panels:
  q=ev[p,'all',FINAL];h=hops[p,'all',FINAL,'connected'];g=hops[p,'all',FINAL,'all_coordinates']
  add(f"**{label[p]}**　只卡方向 {q['physical_direction']} 条，只卡目标 {q['physical_target']} 条，两项均卡 {q['physical_both']} 条。连通的 {h['observed']} 条中有 {h['collisions']} 条非键碰撞，纯 hop=2 为 {h['only2']} 条，纯 hop≥3 为 {h['only3plus']} 条，混合 {h['both']} 条。按原子对分别是 hop=2 的 {h['hop2_pairs']} 对、hop=3 的 {h['hop3_pairs']} 对、hop≥4 的 {h['hop4plus_pairs']} 对。含断连坐标时有 {g['collisions']} 条碰撞，{g['any_unlinked']} 条涉及无图路径原子对。连通轨迹中共 {q['protein']} 条有蛋白碰撞，可与其他原因重叠。")
 add('事件表允许重叠。成环按终图的独立环数是否大于零计。封闭死端要求固定已选边后，至少一个分量即使重分配模板也不能再合法连出一条边。端口命中要求旧端口在筛除表内且参与终态 hop=2 碰撞，包含防御性筛除和终态偏移，不能全部解释为镜像导致。')
 out=[]
 for p in panels:
  for arm in oldarms(p)+tarms(p)[:-1]:
   q=ev[p,'all',arm]
   out.append([label[p],names[arm]]+[q[k] for k in ['cycle','disconnected','closed','mirror_hit','any2','any3plus','protein']])
 add(table(['面板','方案','成环','断连','封闭死端¹','筛除端口命中','连通 hop=2','连通 hop≥3','连通蛋白碰撞'],out))
 add('¹ 封闭死端与成环均需终态坐标，UNCOND 对首遍断连不产生后缀，死端栏的 0 仅表示无可查的断连输出。案例见 [PyMOL 对照清单](CASES_ZH.md)。')
 add('## 8　支持度、工程复核与下一步')
 add('**覆盖度有局部损失**　片段可加载、非空端口和可构造合法树的样本集合均未改变。官方有 34 例减少模板组合，其中 10 例减少候选原子对，原子对总数 3,991 → 3,958。留出有 140 例减少模板组合，其中 11 例减少端位，33 例减少候选原子对，27,813 → 27,472。按单边容量检查，分别从 3,984 到 3,951、27,639 到 27,299。官方 ID 53、54、57 的候选图在新旧模板下均断开，留出 ID 119593 的 18 棵容量可行树在两库均无联合模板解。')
 add('固定参考边及化学条件后，官方多片段联合可表示从 55/73 到 54/73，ID 70 缺少第 0 条边的条件匹配。留出从 255/256 到 251/256，ID 141881、158963、128898、181310 失去联合匹配。参考兼容仅作诊断，不参与推理或样本筛选。上述限制阻止把 M2 宣称为对所有历史化学模式无损。')
 out=[]
 for p in panels:
  v=readj(ROOT/p/'checks/validation.json');q=readj(ROOT/p/'checks/crosscheck.json')
  comp=listed(ROOT/p/'checks/sparse_comparison.csv')
  same=sum(int(z['selected_equal']) for z in comp)
  diff=sum(abs(int(z['success_delta'])) for z in comp)
  out.append([label[p],v['updates'],v['warning_count'],f"{v['max_so3']:.3g}",v['sdf_records'],v['new_sdf'],f"{v['max_roundtrip_A']:.3g}",v['metrics_and_contrasts']])
  add(f"{label[p]}稀疏后缀实跑 {len(comp)} 条。与 W1 全精修的相应轨迹相比，终态哈希相同 {v['bit_equal']} 条，最大原子坐标偏差 {v['sparse_vs_dense_max_A']:.6f} Å，采用判定相同 {same} 条，两个 TRIG 读出的 success 不同 {diff} 条。FP32 重组批次后不保证逐位一致。")
 add('**重组批次的可重复性限制**　对 379 对后缀逐步核对，起点、固定原子端点、随机种子和时间表相同。官方所有自检项一致。留出集原子最大偏差的第 95 百分位为 0.00461 Å，12 条超过 0.01 Å，3 条超过 0.5 Å。留出集逐条 success 均一致，physical 为稀疏 579 条、密集筛选 580 条。不能将两者视为逐位可替换。')
 add('1. ID 164945、种子 14317 的首遍最小非键距离为 1.410 Å。密集组为 1.412 Å，采用后缀，稀疏组为 1.397 Å，保留首遍。两者均失败。\n2. ID 190138、种子 46703 的最大偏差为 0.781 Å，两组都采用后缀。稀疏组仍有硬重叠，密集组只卡方向，两者均未完整通过。\n3. ID 182710 的两个种子 14317、28109 出现终读模板变化。各轨迹差异与首次状态分歧步号见面板下 checks/batch_diagnostics.csv。')
 add(table(['面板','运动更新' ,'告警步','最大 SO(3) 误差','全部 SDF','其中 M2','最大回读误差 Å','独立复算统计项'],out))
 add('无数值熔断，SO(3) 误差小于 10⁻³。SDF 按方案分别存储，包含密集筛选读出和真实稀疏后缀，文件计数存在共享轨迹。RDKit 回读的原子属性、化学键与坐标均通过，未对断连补造后缀。按步告警详见各面板 checks/crosscheck.json。官方 ID 81、种子 14317 在 k=6 出现质心单步 4.042 Å 告警。留出集 4 个告警步也都发生在首遍，其中 ID 174254、种子 46703 的 k=0 位移最大，为 19.458 Å。这些是去噪运动，不适用 W1 额外修正的 0.20 Å 上限。所有告警均保留，未触发熔断。')
 add('**结论边界**　官方首遍 M2 已通过 142 条，短后缀增加 19 条。固定首遍端点时，193 条连通给出了该后缀可触及的计数上界，终版达到其 83.4%。剩余 58 条失败中有 26 条在精修前已断连。其中 9 条来自两版都没有连通候选图的 3 个复合物。留出集仍有 77 条只卡方向或目标，78 条连通后仍有非键碰撞。结果表明图可行性与几何精修均有改善空间，尚未证明模型达到单遍极限。')
 add(f"**通向 v6**　终版在官方 N≥7 时通过 {pct(s['official','7+',FINAL])}，留出同层为 {pct(s['holdout','7+',FINAL])}。建议保留 v5 作为冻结装配对照，把环内修饰与片段间连边分开评价，独立跟踪可表示性和连通性。对无库支持的样本另建从头生成面板，预先隔离父体和骨架，新增真实结构与独立评价。现有自检通过率只支持已知片段任务。")
 (ROOT/'presentation/LAB_MEETING_SUMMARY_ZH.md').write_text('\n\n'.join(text)+'\n')
def paired():
 rows=['# 组会附表｜配对复核','以下所有行按同一复合物与同一种子配对。每格列出终版独赢 / 独输、净变化百分点及父体聚类 95% 区间。Pass@3 按同一复合物配对。详细各组互比见 PAIRED.csv。']
 for p in panels:
  for scope in (['all','strict','unseen','seen','singles','2-3','4-6','7+'] if p=='official' else ['all','2-3','4-6','7+']):
   v=s[p,scope,FINAL]
   rows.append(f"## {label[p]} · {scopes[scope]} · {v['n']} 条 · {v['parents']} 个父体")
   for refset in [oldarms(p),tarms(p)[:-2]]:
    rows.append(table(['指标','终版 · % [95% CI]']+[names[k] for k in refset],[[k,pct(v,k,True)]+[delta(p,scope,FINAL,a,k) for a in refset] for k in metrics+['pass3']]))
 (ROOT/'presentation/PAIRED_ZH.md').write_text('\n\n'.join(rows)+'\n')
def merge():
 for k in 'SUMMARY PAIRED PASS_AT_3 PERFORMANCE REGION FAILURES EVENTS HOP_RESIDUALS PER_TRAJECTORY_RESULTS SPARSE_SUFFIX'.split():
  rows=allrows(k);export(ROOT/(k+'.csv'),rows);assert listed(ROOT/(k+'.csv'))==rows,k
if __name__=='__main__':
 load();summary();paired();merge()
