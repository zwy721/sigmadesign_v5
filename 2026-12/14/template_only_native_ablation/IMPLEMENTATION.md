# 固定端点下的联合端口模板消融

## 代码与数据边界

本目录通过 [run.sh](run.sh) 引用相邻的 [原生条件基线](../native_condition_joint_retest/)。[BASELINE.json](BASELINE.json) 固定其文件内容，采样前 [freeze_ablation.py](scripts/freeze_ablation.py) 核对原配置、面板、脚本、上游源码和资产。正式脚本进入 [RUNTIME_LOCK.json](RUNTIME_LOCK.json)，离线代码哈希另记在 checks/FINAL_VERIFY.json。工作区没有可读取的本地 Git 元数据，ENVIRONMENT.json 分开记录 GitHub 参照版本和本机内容校验。step_000000 是有既往训练历史的阶段起点。

- [基线 core.py](../native_condition_joint_retest/scripts/core.py) 的 sample 只读取已封存的 keys、口袋 graph 和 element，并验证片段内边。相同身份展开得到相同实原子顺序、局部坐标、端口方向表、pair 和 option 序号。剩余容量来自孤立片段封端图可替换的氢。
- 连接视图使用当前实原子、随体移动的局部端口、口袋和时间。位姿视图另建预测组装图。参考连接、训练命中、父分子和联合模板支持标签只在离线评价中使用。静态样本和推断对象中没有测试配体真值跨片段几何。
- [rollout.py](scripts/rollout.py) 全程 no_grad。每个样本与种子只执行一次 sample_ref、初读、构图及前两次刚体更新，再深拷贝可变状态到三组，检查张量存储和字典独立。后续相同样本、种子、位姿的连接读头合并计算。位姿前向额外要求具有相同条件哈希。结果分发时克隆平移和旋转。不存在跨样本或跨种子合并。
- 随机流按 SHA-256 的 v1/id/REAL_START/seed/k/stream 生成。prior、connection_frame、native_frame、reverse 独立，后两者由基线逐图设种。图的边数或顺序改变时，同一随机流不意味着变化边可一一对齐。不同分批也可能改变浮点归约。外生噪声与组、进程和队列顺序无关。

## 固定端点的搜索

[rematch.py](scripts/rematch.py) 的 rematch_fixed_edges 与基线 logit_d 共用 problem、fragments、occupancy。用 native.options 独立核对实原子位点、容量、方向互斥和 patterns 见证。固定 E0 是按候选 ID 排序的四元组列表，每项依次为候选 ID、两个全局实原子索引、键型 1。K0 的每个值为该边原始 options 中的行号，行内两端方向 ID 仍在原有空间中。哈希和严格元组相等断言都保留。对称性只用于离线评价。

1. 在 k=0 调用原 native.select 得到 E0/K0。固定组全程复用该假设。模板组从 k=2 起每两步在当前几何上读头，最后一次为 k=16。传给搜索器的只有当前模板分数、固定 E0、上一次完整合法分配和预算。成键分数单独记入日志。problem 中的 0 和 −1 仅标明保留的 E0 域，构造后断言候选索引恰为 E0。
2. 对每个候选的合法 option，取原头正反两个方向 logits 的算术平均。优化量为所有固定边所选 option 的当前平均 logit 之和。原分配与新分配均用本次前向的同一张分数表。搜索用双精度累加已得到的 FP32 标量，最终比较使用 math.fsum。无换图代价、几何能量、额外分数阈值或端点重选。
3. 通过共享片段划分冲突分量，含同片段不同位点的边，按最小候选 ID 处理。按每个片段需要的位点多重集预筛 patterns。递归时每个片段同时维护已占方向位集和仍能容纳所有所选方向的记录交集。方向重复、交集为空和容量不合法的组合不能成为结果。
4. 分支优先选择剩余可行 option 最少的边，平局按候选 ID。依本次分数从高到低访问 option，等分按原行号。利用每条边最大分数与可行分数的差构造乐观界剪枝。每次进入有未分配边的搜索节点计一次，叶子单列 complete_visits。每个冲突分量至多 4096 个节点，全刷新合计至多 32768 个节点。
5. 每个分量从已有完整解出发，只接受严格改善的完整解。与旧解同分保留旧解，其他同分保留按上述顺序先访问的解。搜索未触限时合并所找到的最好完整解，不保证全局最优。需要继续展开但预算已满时，按预定规则整次回退旧分配，包括已经改善的分量。日志 best_seen 保留触限前已发现的可行分数。reason 分为 improved、no_improvement、budget_keep 和 empty。
6. 保留空集和部分图。每次刷新独立调用 build，即使搜索结果没变。预算回退发生在搜索内部。任何 build 错误均计 condition_error 并终止该条轨迹，保存尝试的假设、步号和异常。首次构图失败由三组共同承担。成功构图和失败尝试的计数分开，失败尝试没有后续运动测量。

### 与完整动态策略的差别

DYNAMIC 直接使用原 [native.select](../native_condition_joint_retest/scripts/native.py)。每次从空图按 Single−NoBond 降序处理。跨连通分量可接受到 −4.59511985，分量内要求非负。容量充足时优先 greedy，在待加入边有冲突时才以该边及相关已选边调用 [logit_d.repair](../../../experiments/2026-12/13/edge_score_calibration/scripts/logit_d.py)，兼顾加入收益与模板损失。没有边数配额。模板组固定全域、用上次完整解起步、主动搜索所有相关分量，不构造 pending edge。两组的差值包含这些策略差异，不能单独识别端点变更的因果效应。

## 原生构图与运动

[原构造器](../native_condition_joint_retest/scripts/native.py) 从假设重算化学属性、dummy、mask、virtual、原生边类型、三角化边与目标。扭转连接目标为两端模板长度的均值，anchor 对侧 dummy 目标为 0，三角化目标来自邻片段局部 dummy 与关联原子距离。有效原生边的当前距离与目标距离绝对差按同一 2.7 Å 尺度进入距离编码器。刷新前后对全部实原子世界坐标和局部实原子逐元素判等。有效输入哈希覆盖当前未掩蔽的配体坐标、条件边与类型、目标、距离偏差和质心偏移。它是条件几何变化的检查，实际嵌入和伪力在接口案例中另行捕获。

[原 move.advance](../native_condition_joint_retest/scripts/move.py) 每一步更新当前坐标、动态接触和距离编码。原生质量、受力掩码和惯性沿用基线。用局部偏移 δ 将实原子原点换到原生力矩原点，T_native = T + Rδ，积分后 T′ = T_native′ − R′δ。只在不可辨旋转轴投影掉力矩，按原规则稳定化奇异惯性。使用原生伪力、刚体更新、score 和 diffuser.reverse。没有外力、边界、重嵌入或修复。

## 评价、成本和复核

- [process_ablation.py](scripts/process_ablation.py) 在后处理进程读入参考。free 使用 k=17 保存的成键和全模板 logits，经原 assess.final 与 decoder_D 执行 0.5 阈值和原搜索预算。last 在同一套坐标上使用最后运动假设。restricted 在 FIXED 与 TEMPLATE_ONLY 各自的终态模板 logits 上同从 E0/K0 重搜。K0 直接按初始分配检查。后两种无需新前向。终态判定只调用原 [assess.quality](../native_condition_joint_retest/scripts/assess.py)。另确认多片段无边不得成功。
- absolute_pass 要求非空且 E0 上每条实测键长均为 1.10–2.00 Å。raw_bonds_ok 另要求刚体、化学、连通、碰撞和区域通过，去掉依赖模板的方向与相对长度判据，仅作几何诊断。相同 E0 和坐标的 last、restricted、K0 逐项检查长度、非键碰撞、口袋碰撞及区域指标不变。没有另加完整键角、平面性或扭转质量测试。
- 事件 trace 的 Q_old、Q_new、Q_after 对应换图前、同坐标换图后、该图运动一步后。前三类距离误差为未掩蔽原生有向边的平均绝对误差，方向失败按实连接计，一端不合格即计一次。无定义项为空。刷新平均按事件计，重复事件不能视为独立样本。动态换端点时前后测量的边可变，单列 scope。
- template_refreshes 统计至少有一条保留边改变 option 的刷新次数，swaps 为此类边次。reversals 是连续存在边的 A→B→A 回切次数，跳过停留，returns 统计切回任一此前使用过的 option。endpoint_refreshes 统计有增删的刷新，replaced 为每次增删数的小者。初次选定和共同自由终读不计入运动刷新。
- NFE 和 head_calls 为逻辑调用。无候选时未执行头，记 0。共享前缀计入各自逻辑耗时，批次时间按图分摊。日志 physical_docking 和 physical_connector 记录实际处理的图数，不等于批次数。搜索、构图、终态解码和受限终读耗时用秒，均与并行墙钟分开。
- [results.py](scripts/results.py) 以计划轨迹为分母，失败无 TP，所有真边计入召回分母。按父分子整体抽取 10000 次，每次抽取原父分子数，保留父分子的全部复合物及种子，并按当次实际轨迹数计算配对均值。百分位区间用 2.5% 和 97.5%，种子 81271。单一父分子分层不报区间。[verify_results.py](scripts/verify_results.py) 复查任务一致性、端点、随机流、预算、检查结果、汇总与 SDF。

