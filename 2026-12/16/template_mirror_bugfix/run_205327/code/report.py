from common_io import *
from collections import Counter
data=listed(O/'SUMMARY.csv')
S={(r['scope'],r['arm']):r for r in data}
HOPS={(r['scope'],r['arm']):r for r in listed(O/'HOP_RESIDUALS.csv')}
D={(r['scope'],r['left'],r['right'],r['metric']):r for r in listed(O/'PAIRED.csv')}
E={(r['scope'],r['left'],r['right']):r for r in listed(O/'EDGE_CHANGES.csv')}
names={'all':'全部','2-3':'N = 2–3','4-6':'N = 4–6','7+':'N ≥ 7','first32':'前 32 个父体','next96':'后 96 个父体'}
def ci(r):return f"[{float(r['lo95']):+.2f}, {float(r['hi95']):+.2f}]"
def table(cols,rows):
 return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join(['---']+['---:']*(len(cols)-1))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
order=[f'{a}_{g}_{p}' for p in ['TRIG','UNCOND'] for a in ['P','M1','M2'] for g in ['ZERO','W1']]+['R_BASE','R_M2_BASE','R_W1','R_M2_W1','R_W2','R_M2_W2']
def mainrow(a,sc='all'):
 r=S[sc,a];n=int(r['n'])
 return [a,r['complete'],r['physical'],r['success'],f"{100*int(r['success'])/n:.2f}%",f"{float(r['pred_MAE']):.4f}",f"{float(r['end_to_end_s']):.1f}"]
def hoprow(a,sc='all'):
 r=HOPS[sc,a]
 return [a,r['observed'],r['missing'],r['failed'],r['only_hop2'],r['only_hop3plus'],r['mixed'],r['pairs2'],int(r['pairs3'])+int(r['pairs4plus'])]
def pairrow(sc,a,b):
 r=D[sc,a,b,'success'];s=D[sc,a,b,'physical'];e=E[sc,a,b]
 return [a,b,f"{int(float(s['net'])):+d}",f"{int(float(r['net'])):+d}",r['increased']+'/'+r['decreased'],f"{float(r['delta_mean']):+.2f}",ci(r),e['changed']+'/'+e['both']]
def report():
 intro="""# 模板端口翻折修复 · 384 对冻结验证

**建议把 M2 作为候选补丁审阅。** 原版 W1 触发精修通过 263/384，M2 同策略通过 282/384，净增 19，按父体聚类的成功率差为 +4.95 个百分点，95% CI 为 [1.04, 9.11]。M2 对比只做解码掩蔽的 M1 净增 5，区间跨零，尚不能确认 M2 更优。M2 的实际非键碰撞比 M1 多 3 条。

## 实验边界

物理 GPU 0，NVIDIA A100-SXM4-80GB，UUID 为 GPU-97064dc3-a6e1-49aa-a982-c64211930d9f。主进程及 4 个工作进程均验证设备，只暴露 CUDA_VISIBLE_DEVICES=0。日志见 checks/gpu0_before.csv 和 logs/gpu.log。冻结 C0 step_000000 和 SigmaDock，零训练。主目录与历史归档保持原样。未使用官方 100 复合物测试集。这里复用历史实验的运行环境和 v4 的只读依赖，不能据此推断干净环境独立复现。

128 个 dev 父体，每个固定种子 14317、28109、46703。核验了输入、权重、先验、旧结果及轨迹的哈希。3,840 次新采样或精修尝试中有 3,742 次输出，51,252 次运动更新逐步核查。另对 3,072 条历史记录中的 2,967 个输出独立复算。20 个批次实测总用时 3,912.29 秒，含工作进程启动。各方案共享主采样，TRIG 耗时按实际批次用时和采用触发条件的工作量分摊。M1 包含重复核验开销。表中各行时间不能相加，也不能据此比较纯推理速度。

预测树沿用 OLD18_TREE_OPEN，参考树沿用原 REF25_REFRESH_T 的 24 步主过程，固定真实端点。精修均沿用 T15_ORIGNOISE 的第 8 步至第 17 步。W1 仅精修时排斥，W2 同档覆盖主过程和精修，在 t ≤ 0.35 生效。沿用温和档 α = 0.12724007666110992，单对上限 0.978546142578125，hop ≤ 2 不直接加力。TRIG 对已连通但未通过的主结果触发精修，精修成功或最小非键距离严格增加时才采用。UNCOND 使用全部可运行的精修结果。原树未连通导致精修不可用的轨迹按失败计入 384。参考树原有容量失败 3 条仍保留。

## 主要结果

"""
 body=table(['方案','有输出','physical','success','完整通过率','MAE Å','秒'],[mainrow(a) for a in order])
 conclusion="""

### 1. 单修模板

相对 P_ZERO_TRIG，M1_ZERO_TRIG 的 physical 和 success 各增加 15、9，M2_ZERO_TRIG 各增加 20、17。UNCOND 下 M1 各增加 13、9，M2 各增加 16、17。这里 ZERO 仍按指定的时间表精修。

### 2. 与排斥叠加

W1 单独对 TRIG 各增加 10。M2 与 W1 合用相对 P_ZERO_TRIG 各增加 32、29，达到 306/384 和 282/384。直接相加预测各增加 30、27，交互差均为 +2。success 的交互差 +0.52 个百分点，95% CI 为 [−0.78, 2.08]。数据与近似可加相容。M1 合用各增加 30、24，交互差均为 +5。UNCOND 下 M1 合用各增加 28、22，M2 合用各增加 30、31。四种差中差的区间见 INTERACTIONS.csv。

### 3. 冻结 C0 的输入与选边

M1 在原 Layout 上从解码器候选集合中移除方向。全部 8,184 次刷新都用同一姿态、原始 Layout 与同一编码特征，在无掩蔽和有掩蔽的解码域上核对了两向 bond_head 输入、输出的字节哈希和模板分值。对应摘要见 checks/*_equal.csv。掩蔽改变选边后轨迹会分叉，逐位结论仅对相同输入成立。

M2 直接使用重建库。384 个相同先验姿态中，162 个的候选计数变化，160 个的 residual 变化。5,793 个共同位点中 612 个计数变化，107,637 个共同位点对中 5,683 个 residual 变化。21 个姿态的候选边集合缩小，详见 checks/layout_delta.csv。对比 P、M1，M2 的主读出分别有 112/384、110/384 条选边改变。M2_W1_TRIG 对原版 W1 的共同输出有 91/351 条选边改变，新增与移除各 253 条边。全体成功净增 19 来自 34 胜 15 负。比较使用全局原子对，避免重编边号造成假变化。

M2 对 M1 的 success 在 ZERO 和 W1 的 TRIG 下分别 +8、+5，UNCOND 下分别 +8、+9。W1 TRIG 的 95% CI 为 [−1.56, 4.43] 个百分点，physical 净增 2，ok_nonbond 净减 2。可以确认输入分布变化，在这批样本中总成功数略高，无法证明等效或普遍优于 M1。

### 4. 哪些碰撞仍然存在

M2_W1_TRIG 有 28 条实际非键碰撞，另有 21 条未输出。19 条包含 hop 2，19 条包含 hop ≥ 3，交集为 10 条。总共有 20 对 hop 2 和 93 对 hop ≥ 3。原版 W1 与 M2 均输出的 351 对中，25 条碰撞消失、10 条新增、17 条持续存在。轨迹数减少并不意味着碰撞原子对总数减少。原版 111 对，M2 为 113 对。hop 是最终共价图最短路，单靠 hop 无法认定全部剩余碰撞的成因。

"""
 residuals=table(['方案','输出','缺失','碰撞轨迹','仅 2','仅 ≥3','两者都有','2 原子对','≥3 原子对'],[hoprow(a) for a in order])
 tail="""

原来命中被筛除端口的 P_W1_TRIG 21 条中，M2 有 20 条输出，19 条无非键碰撞。R_W2 对应 21 条均有输出，17 条无非键碰撞。历史 4 条不符合给定三类的轨迹仍然有碰撞，见 checks/historical_followup.csv。

参考树 R_M2_W1 与 R_M2_W2 的 physical 分别为 308、313，success 为 278、280。N ≥ 7 的 102 条中，W1 非键碰撞由 37 降至 26（25.49%），W2 由 32 降至 23（22.55%）。这是固定参考树与当前条件下的观察值，不能解释为理论上限。

## 验收和后续审阅

全部 622 次由映射新增的 <1.60 Å 接触已清除。指定平面对照完全保留，128 个参考真图的 541 条边及联合模式通过。仍需注意 6 个 M2 端点的 label_distance 变差，以及全库 94 个 body 的组合减少。全量清单与两次静态预检失败见 AUDIT_ZH.md。本轮采用静态硬测试、冻结回放完整和主要通过数相对旧对照改善作为审阅依据。未预设显著性或等效性门槛。补丁只适用于新建模板库，不能自动更新既有缓存。不要覆盖历史 bodies.pt 或标签。

templates_fix.patch 已在主目录和 standalone 目录通过 git apply --check，只在实验副本上试应用，生成文件与实际运行的 code/templates_fixed.py 逐字节一致。补丁没有合入。

## 文件导航

- AUDIT_ZH.md、PROTOCOL.json、checks/unit_tests.json 和 checks/verification.json 记录静态依据、规则、测试与回放。
- PAIRED_ZH.md、PAIRED.csv、METRICS_CI.csv、SUMMARY.csv 和 INTERACTIONS.csv 提供配对与分层统计。
- PER_TRAJECTORY_RESULTS.csv 包含 21 个报告方案的 8,064 行。samples 保存实际运行的 10 个组的原始记录。基线来自旧归档。
- HOP_RESIDUALS.csv、CLASH_TRANSITIONS.csv、EDGE_CHANGES.csv、checks/hops_by_endpoint.csv 和 checks/edge_changes.csv 记录残余与变化。
- PERFORMANCE.csv 和 logs/performance.jsonl 分别记录各策略分摊耗时和实际采样批次墙钟时间。可从原项目根目录用 bash 本实验目录/start.sh final_check 重核哈希与输出。所有路径按当前项目布局解析。
"""
 (O/'REPORT_ZH.md').write_text(intro+body+conclusion+residuals+tail)
 text=['# 配对结果与父体聚类区间','同一个父体的 3 个种子一起重采样。每层按父体编号排序，NumPy default_rng(81271) 有放回抽取 10,000 次，取均值差的 2.5% 与 97.5% 分位数。区间未校正多重比较。二元指标的差值单位为百分点，左减右，胜负包含未输出导致的失败。MAE 只比较两边都有测量值的样本。选边列为全局原子对集合变化的轨迹数除以共同有输出数。','PAIRED.csv 包含全部 31 个对比及 14 个指标的分层差值和区间。METRICS_CI.csv 提供各组独立估计与区间。缺失输出在二元指标中记 0，实际观察到的非键碰撞另列于 HOP_RESIDUALS.csv。CLASH_TRANSITIONS.csv 的轨迹与原子对转移均限于共同输出。']
 for sc,title in names.items():
  r=S[sc,'P_BASE']
  text.append(f"## {title} · {r['parents']} 个父体，{r['n']} 对")
  text.append(table(['方案','有输出','physical','success','完整通过率','MAE Å','秒'],[mainrow(a,sc) for a in order]))
  text.append(table(['左','右','Δ physical','Δ success','成功胜/负','成功差 pp','95% CI pp','选边变化'],[pairrow(sc,a,b) for g,a,b,k in D if g==sc and k=='success']))
 (O/'PAIRED_ZH.md').write_text('\n\n'.join(text)+'\n')
if __name__=='__main__': report()
