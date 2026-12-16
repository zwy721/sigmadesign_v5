"""Render only from locked result files. Does not import inference."""
from pathlib import Path
import csv,json
from collections import Counter
o=Path(__file__).resolve().parents[1]
def rows(k):
 with (o/(k+'.csv')).open() as f:return list(csv.DictReader(f))
def read(k):return json.loads((o/(k+'.json')).read_text())
p=read('PROTOCOL');a=read('checks/unseen_audit')
S={(r['scope'],r['arm']):r for r in rows('SUMMARY')}
P={(r['scope'],r['comparison'],r['metric']):r for r in rows('PAIRED')}
strict,parent,full,seen=p['scopes']
orig,tree,op,u,v,t,w=p['reports']
short=dict(zip(p['reports'],['原始','树','防封闭树','树全精修','防封闭树全精修','树触发','防封闭树触发']))
lines=[]
def add(s):lines.append(s+'\n')
def table(header,rs):
 lines.append('| '+' | '.join(header.split())+' |')
 lines.append('|'+'---|'*len(header.split()))
 for row in rs:lines.append('| '+' | '.join(str(x) for x in row)+' |')
 lines.append('')
def dp(g,x,y,k):
 r=P[g,x+' - '+y,k]
 return '—' if not int(r['n']) else f"{r['gain']}/{r['loss']}，{float(r['pp']):+.2f} [{float(r['lo95']):+.2f}, {float(r['hi95']):+.2f}]"
add('# 官方复核的证据与完整分层')
add('## 训练暴露与适用范围')
add('按发布版本对应的三阶段成功更新记录重建黑名单。下表访问数含重复。用连接路线清单只能映射到 8,200 个父体，另以全训练复合物索引补齐 158 个。所有 228 条 PARENT_HISTORY 行逐阶段回查一致。以未截断的骨架字符串独立复核，结果见 checks/independent_exposure.json。')
table('阶段 成功访问 复合物 路线池内父体 全部父体',[[k,z['logs']['visits'],z['logs']['unique'],z['pool'],z['full']] for k,z in a['stages'].items()])
add('规范异构 SMILES 用于匹配父体。没有库内 graph ID 的分子按官方规范 SMILES 的去重排序赋本地 ID，重复分子共用同一簇。Murcko 骨架移除手性，所有无环分子共享空骨架。严格双未见复合物编号为 '+ '、'.join(map(str,a['scopes'][strict]['ids']))+'。')
table('面板 复合物 规范父体 轨迹 父体命中 骨架命中',[[k,z['n'],z['parents'],3*z['n'],z['parent_hit'],z['scaffold_hit']] for k,z in a['scopes'].items()])
add('四个面板相互嵌套或互补，不能相加。官方 100 例中有 13 例无 core ID，10 例在冻结库中缺孤立片段变体，均在清单记录。其余 77 例全部运行。单片段 ID 为 12、90、97、99，单列 12 条，不计入组装率。')
add('官方测试集在 12 月 14 日的 native_condition_joint_retest 中用于旧版 FIXED/DYNAMIC 闭环验证，实际重合 74 例，其中包括全部 17 个双未见父体。核对 run_234134、run_113534、run_152556 与 run_131425 的归档输入，未发现官方复合物参与无环树、Tree DP、防死端守卫或小 t 精修的开发或调参。双未见只约束 C0 三阶段，不保证上游权重、口袋或片段库从未接触相关结构，也不能称历史完全未查看的盲测。')
add('### 外部资料仅备查')
add('CrossDocked 两个镜像以相同相对路径合并，去掉官方 train 和 test 后检查 83,368 个额外文件。外部计数按文件，未合并不同来源的重叠父体。仅检验可读 SDF、双未见、多片段和全部孤立片段可用，未验证外部样本的全部模板、口袋或成键。未解析样本和例外见 checks/unseen_audit.json。')
table('来源 扫描文件 双未见且库支持 规范父体 邻接pocket10文件',[[k,sum(d['counts'].values()),len(d['entries']),len({v[1] for v in d['entries']}),sum(v[3] for v in d['entries'])] for k,d in a['external'].items() if isinstance(d,dict) and 'entries' in d])
add('## 运行契约')
add('五臂共享持久化的 sample_ref 初态和按官方复合物 ID、REAL_START、种子、原步号及命名流派生的外生随机条件。FP32，禁用 TF32，确定性算法。全部使用相同 C0、SigmaDock EMA 和 r7.2-port-repaired。C0 是已训练的阶段起点。全程不训练，不使用参考边、参考模板和参考三维位姿，不加力、裁剪或修复。')
table('简称 方案',[(short[x],x) for x in p['reports']])
add('原始使用 decoder_D。两种树解码运动期分数下限为 −4.59511985，终读只取非负分数且无连通奖励。防封闭树试加边后，要求所有未完成分量仍至少有一条可行外桥。三者共有最多四次芳香回切尝试。首遍 17 步，偶数步刷新，17 终读。锁定连通可构图树，保持 T、R 位不变，从 k=8 沿同表运行 9 步，t 从 0.148777857 降至约 10⁻⁹，尾噪由 0.02802768 降至 0.00034602。8、10、12、14、16、17 以 Tree DP 重选合法模板。')
add('全精修无条件使用可执行的后缀结果。触发口径仅在首遍连通可构图且 success 未通过时触发。通过则采用，仍失败则要求 min_nonbond_A 严格增大，平局或无输出保留首遍。两个口径共享相同后缀轨迹。')
add('主表将未输出、断连或不可构图记零，原始组件另存 raw_ 列。physical 要求非空连接、化学有效、连通、键长 1.10–2.00 Å、跨片段原子对至少 1.10 Å、非键至少 1.60 Å、蛋白至少 1.50 Å，片段中心半径及最近口袋距离达标。success 直接沿用 assess.quality，含刚体、目标误差 ≤0.35 Å 和适用端点方向余弦 ≥0.35。单片段无跨片段键，physical 无组装解释。')
add('## 完整配对结果')
add('以下计数均含计划内失败。配对单元格为独赢/独输，净差及 95% 区间，单位为百分点。使用 NumPy default_rng(81271) 对规范父体整簇重采样 10,000 次，保留父体下全部复合物和种子。分种子表仅取指定种子。区间跨零表示证据不足。未按多重比较校正，主要判定只使用预登记条件。')
for g in p['scopes']:
 add('### '+g)
 table('方案 分母 有输出 原始连通 可构图且连通 碰撞 区域 physical success',[[short[x]]+[S[g,x][k] for k in 'n complete raw_connected connected collision_ok region_ok physical success'.split()] for x in short])
 table('左减右 physical success',[[short[x]+' − '+short[y],dp(g,x,y,'physical'),dp(g,x,y,'success')] for x,y in p['comparisons']])
 table('子集 轨迹 原始physical→主候选 原始success→主候选 physical配对 success配对',[[z.split('/')[-1],S[z,w]['n']]+[S[z,orig][k]+'→'+S[z,w][k] for k in ('physical','success')]+[dp(z,w,orig,k) for k in ('physical','success')] for z in [g+'/'+k for k in ['N2-3','N4-6','N7+','14317','28109','46703','cycle','acyclic']]])
add('原始组有 167 条连通。其中官方 ID 73、种子 46703 在原生回切时遇到非环原子芳香标记，无法作为运动条件重建，故可构图且连通为 166。该条原始 physical 与 success 都为零。')
add('### 单片段另列')
table('方案 分母 有输出 原始清洗 原始区域 原始success',[[short[x]]+[S['singleton',x][k] for k in ['n','complete','raw_valid','raw_region_ok','raw_success']] for x in short])
add('## 机制拆解')
add('下表只在各自后缀有输出的配对上比较。中列用精修末态坐标配首遍模板复评分，最后一列在同样坐标上用最终模板复评分。后两列差值只反映模板解释。精修运动中允许模板更新，因此第一段差值反映实际坐标变化，不能分解为某一种力或模型机制。')
table('面板 精修路径 指标 对数 首遍 换坐标保原模板 同坐标终读',[[r['scope'],short[r['arm']],r['metric'],r['n'],r['before'],r['pose_old_template'],r['after']] for r in rows('MECHANISM') if r['scope'] in [strict,full] and r['assignment']=='all'])
add('### 成环与断连')
table('面板 方案 成环 有输出但断连 含封闭分量',[[g,short[x],S[g,x]['cyclic'],int(S[g,x]['complete'])-int(S[g,x]['raw_connected']),S[g,x]['closed'] if x!=orig else '—'] for g in [strict,full] for x in [orig,tree,op]])
add('成环按边数 + 分量数 − N 大于零判定。封闭分量在当前边集固定、允许重配模板的前提下不存在容量及联合模板兼容的出桥，不看分数。按分量逐项见 checks/closed_components.csv，按轨迹见 TRANSITIONS.csv。')
add('### 碰撞转化与径向漂移')
table('路径 初始非键距离Å 对数 已消除 距离变化中位Å physical success',[[short[r['arm']],r['low_A']+'–'+r['high_A'],r['n'],r['resolved'],round(float(r['median_delta_A']),3) if r['median_delta_A'] else '—',r['physical'],r['success']] for r in rows('checks/clash_severity_transitions') if r['scope']==full])
table('路径 配对数 半径变化中位Å P95Å 质心总位移中位Å 区域独赢 区域独输',[[short[r['arm']],r['n']]+[round(float(r[k]),3) for k in ['radius_median','radius_p95','com_total_median']]+[r['region_gain'],r['region_loss']] for r in rows('checks/radial_drift') if r['scope']==full and r['readout']=='selected'])
add('## 耗时与验收')
add('多片段在同一物理 GPU 0 顺序运行，UUID 与进程见 checks/gpu_snapshot.csv。四个常驻进程，每批最多四图。实测为各自波次墙钟，不含工程回归、进程预热及 CPU 导出。首遍 ORIG 实测含先验生成。全精修总时长为首遍与后缀相加。触发口径按各批活动轨迹分摊的后缀工时占比估算，实际部署可能有额外调度开销。')
table('路径 独立波次秒 全程秒 相对原始 总运动步 头调用 触发 采用',[[short[r['arm']],round(float(r['measured_wall_s']),2) if r['measured_wall_s'] else '—',round(float(r['estimated_total_s']),2),f"{float(r['ratio'])*100:.2f}%",r['logical_steps'],r['heads'],r['trigger'],S[full,r['arm']]['adopt']] for r in rows('PERFORMANCE') if r['panel']=='test'])
add('判定要求每个家族的无条件和触发版本各自相对原始基线在严格双未见面板的两项净增均为正，全部多片段两项区间下界均为正且各种子方向为正。另检查原始区域通过率差的区间上界未低于零、无硬错误、部署估算不超过 115%。两家均通过时依次比较严格面板 success、physical、全部面板 success、physical，全同优先防封闭。')
for x,d in read('checks/promotion')['votes'].items():
 add('**'+x+'** '+('通过' if d['passed'] else '未通过。未达到的检查项为 '+ '、'.join(k for k,b in d['checks'].items() if not b))+'。')
e=read('checks/engineering');vfy=read('checks/verification')
add(f"开封前第一次训练回归在断连跳过检查处发生 Python 变量名冲突，已封存于 checks/preopen_attempt_1。仅改 runner.py 局部列表名，协议与其他哈希不变。第二次六例回归完成 {e['steps']} 步，刷新及精修起点位移为零，原点换算最大误差 {e['max_origin_error_A']:.3g} Å，旋转误差 {e['max_ortho_det_error']:.3g}。")
add(f"CPU 原始复评分 {vfy['rescored']} 个输出，差异 {vfy['rescore_mismatches']}。含触发副本共 {vfy['sanitized']} 条 Kekulé SDF 经磁盘回读和 RDKit 清洗，元素、形式电荷、氢数、芳香性及键图一致，蛋白原坐标系最大单原子误差 {vfy['max_atom_error_A']:.8f} Å。缺输出的轨迹没有伪造 SDF。")

add('## 区域判定的缺输出拆解')
add('原始组的断连坐标仍可计算 raw_region_ok。无条件精修跳过断连后没有坐标，raw_region_ok 记零。下表将此类损失和可比较坐标之间的得失分开，不改变上述锁定结论。')
table('面板 路径 无输出 缺输出中原始区域通过 双方有输出 实际独赢 实际独输 锁定净值', [[r['scope'],short[r['arm']]]+[r[k] for k in ['skipped','orig_region_pass_among_skipped','observed_pairs','observed_gain','observed_loss','locked_net']] for r in rows('checks/region_accounting') if r['scope'] in (strict,full)])
(o/'DETAILS_ZH.md').write_text('\n'.join(lines)+'\n')
