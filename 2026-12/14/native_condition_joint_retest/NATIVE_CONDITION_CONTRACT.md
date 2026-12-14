# 预测端口与 SigmaDock 原生条件的输入契约

## 数据、模型与两套视图

本实验仅使用本机安装的代码与权重。SIGMADESIGN_ROOT 指向相邻 sigmadesign_v4，SigmaDock 原生源码位于该目录的 upstream/SigmaDock/src/sigmadock/。用当前 sigmadesign5/connection_input.py 的 FrozenEncoder 严格装载原生 EMA，用 sigmadesign5/net/connection_decoder.py 装载 base_D 的 decoder。冻结权重，eval、no_grad、FP32。模型文件、r7.2-port-repaired 和映射表的实际 SHA-256 见 ASSETS.json。无新输入通道、网络层、损失、训练或力场。

- 预测视图只读取上次清单同一 ID 的白名单 inputs/ID.pt，字段为 keys、graph 和 element。片段键唯一确定实原子局部构象、内部图、可替换氢容量、端口、局部 dummy 坐标、模板组合及其编号。每次调用连接头时用当前实原子与所属刚体的局部端口展开坐标，重新调用训练时的 FrozenEncoder.graph 和连接头。该视图没有原生边界。这里的 pos_0 与 pos_t 相同只用于无边界的连接输入。
- 位姿视图由 scripts/native.py 的 build 重新构造。它读取同一实原子顺序、口袋、冻结模板和刚选出的候选及模板选项。每次刷新重新产生分子化学图、特征、dummy、掩码、virtual、三角化及距离缓存。没有向连接头回传改写过的位姿 Data。
- 全局实原子索引为各片段按清单顺序拼接，片段顺序不因假设而变。候选 e 确定两个实原子，选项 k 确定两个全局方向编号，映射至片段内方向后必须同时属于一个完整合法 patterns 记录，并且方向不重复。joint_patterns 给出每片段第一个覆盖所选方向集合的记录号。某个记录中未用的方向不自动形成外键。dummy 的节点编号只在本次条件中有效，跨刷新追踪使用 e、k、所属片段、anchor 和 mate。
- 连接模型输出 NoBond 与 Single 的分差及双向平均的模板分数。局部 dummy 坐标由冻结模板提供。联合兼容由 patterns 约束和搜索获得，没有另建坐标回归头。冻结候选仅允许跨片段单键。双、三、芳香等跨片段键不强行降为单键。内部图保留自身键型。

## 条件选择与刷新

两预测组在 k=0 共用同一次前向、选择和条件构造，并复用相同状态的骨干调用。固定组保持该假设到第 16 步。动态组在 k=2、4、6、8、10、12、14、16 从完整合法候选域重算。初次与此后使用相同规则。端口距离不构成硬裁剪。

1. 按 Single−NoBond 降序，稳定打破平局。为连接不同连通分量，给该类候选加 log(99) 的连通性先验，容许原始分差低至 −4.59511985，约为 1% 的成键概率。已在同一分量的候选要求分差非负。该先验有意允许低概率连接，需结合错误强化分析解读。允许多连、少连和空条件，没有按片段数设边数配额。
2. 使用孤立片段封端化学的可替换氢数检查剩余容量。调用归档 logit_d.greedy、occupancy 与 repair，保留已选端点，冲突时在受影响子图上重分配模板。每冲突最多 4,096 个搜索节点，每输入 32,768 个。若无合法分配则保留未连接片段，并记录 incompatible、capacity 或 budget。该有界选择器不保证找到所有可行配置。
3. ORACLE_NATIVE 只取真实跨片段端点与键型，不读参考 3D。按两端冻结端口半径的差值绝对值从小到大选择，冲突搜索优先覆盖可表达的真实端点。不可表达和数量缺口分别保留。三个组共用同一个 build。没有用评估图为预测组补边。partial、no_condition 和 single 明确区分。空假设仍构建保留全部实原子、内部图和原生 virtual 的图。构造异常记为 condition_error，禁止用空假设吞掉异常。
4. 两预测组在 k=17 重新执行相同预测和原始 decoder_D。终读使用原始 0.5 阈值，无连通性奖励。运动条件和读出各自独立评估，主要终点只用共同读出，Oracle 仅按条件图计几何。

## 原生骨干实际消费的特征

先在孤立片段分子上按假设扣除被替换的氢并添加单键，再用 RDKit 更新化学属性。从该暂定图按假设切回指定片段，调用 chem/fragmentation.py 的 fragment_on_bonds_with_mapping、get_fragmented_anchors_dummies、get_torsional_neighbors、get_triangle_equality_mapping 和 get_all_virtual_nodes_per_fragment。原生 data.py 的 overconstrained dummy 掩码规则来自当前暂定图的相邻可转动键，ignore_conjugated=False。用 chem/processing.py 的 get_global_ligand_graph 及 get_global_interaction_graph 构造实际节点、化学边及属性和全局消息边。保留两侧三角化、重复有向边及原始类型。virtual 使用掩码下的环中心或原生质量加权中心。dummy 与 virtual 均随所属片段旋转和平移，不进入最终分子原子计数。

原生构图函数用坐标相等判断复制端点。脚本为这个离散索引操作暂时给实原子分配唯一坐标，RDKit 切键复制坐标后按共价邻居与复制对象确定 dummy ID。virtual 单独用真实局部模板计算。占位坐标在输入 backbone 之前全部删除，从未用作目标距离或采样位姿。新生成的逐边顺序、类型、掩码和实际入网端点在每次构图及每步组批时逐项断言。

| 边类型 | 当前距离 | 目标距离 |
|---|---|---|
| ligand_torsional_bond | 两个实 anchor 的距离 | 两侧合法模板 anchor 到各自 dummy 的局部长度均值 |
| ligand_anchor_dummy | anchor 到另一侧复制它的 dummy | 0 |
| fragment_triangulation | anchor 到对侧 anchor 的局部成键邻居 | 对侧复制该 anchor 的局部 dummy 到该邻居的局部距离，含原生定义的 dummy 邻居 |

目标按有向边缓存。scripts/move.py 中 pos_0 是与采样位姿独立的局部坐标，不能单独表示多片段共同参考。针对三类边在原有 distance_encoders 的 forward_pre_hook 处传入 |d_current − d_target|，两者均以 Å 除以 2.7。只替换这一输入，原距离编码、类型专用 mixer、向量方向、角特征和消息传递保持冻结，钩子在前向结束后立即移除。每次核对真正收到数据的编码器及其输入条数。所有其他边使用原生编码。动态接触由 _update_batch 从当前位姿重算，checkpoint 中复合物接触截断 4 Å、虚拟接触截断 15 Å、额外配体间接触关闭。条件图可以有环，两端半径可能不同，逐边目标并不保证存在同时满足全部目标的三维构象。

## 运动与数值处理

- 先验是原生 sample_ref。所有组共享实原子刚体初态，无参考配体质心、朝向或拟合变换。使用 sampling.py 的 power Euler 网格 linspace(1, 0.001, 18)³ 和二次噪声日程，17 次更新。外生噪声与随机边框架按 ID、REAL_START、seed、step 和独立流名做 SHA-256 派生，无组别或进程号。禁用 TF32，启用确定性算法。无 MMFF、外加吸引势、排斥、区域壁或平移裁剪。
- 力通过 _compute_forces 的 get_lig_idxs 掩码产生。质量、惯性由原生 get_fragment_mass_inertia 在当前坐标计算。实原子和未掩蔽 dummy 具有单位质量，virtual 不计质量或力。实原子中心 T 保持不变，暂用 T_native = T + R·mean(q_valid)/2.7 作为力矩与积分原点，更新后按新旋转逆换算。刷新前后实原子坐标逐点相等。原生 linear_mechanics、_predict_fragment_updates、_compute_scores 和 diffuser.reverse 负责运动。
- 原入口 _compute_fragment_dynamics 对质量小于 2 有断言。三组统一直接调用其中的质量、惯性与伪力投影函数，保留质量 1 片段的平移。对惯性特征值不超过 max(10⁻¹⁰, 10⁻⁶ λmax) 的不可观测方向投去相应力矩，并仅在该子空间对惯性加单位阵，以避免奇异求解。其余方向保持原生求解。此处理与刚体原点换算是必要的适配。
- 位置和标签的输入来源分离。Oracle 和后处理读独立审计布局的 links。预测视图不接收该缓存。数据加载及校验可读取布局文件的哈希。预设口袋作为已知输入，实验不评估口袋定位和片段身份生成。

## 验收记录

[INTERFACE_CHECK.json](INTERFACE_CHECK.json) 包含物理 7 号 GPU 在新入口上的运行结果。样本 43 选取两端等长、能精确构造参考坐标的合法选项，仅为验收构造一个相容参考，不调整采样坐标。用相同切口调用原生 SigmaDataset.fragment_and_annotate，保留原生距离编码与力学作为对照。节点、掩码、边、键特征、索引一致。目标距离最大差 1.79×10⁻⁷ 原生单位，边嵌入最大差 1.09×10⁻⁶ 以内，平移和旋转单步最大分量差分别小于 1.3×10⁻⁶ 和 10⁻⁷。只在这类可对齐表示上验证等价。

样本 13 在实原子坐标不变时替换两个经全图自同构检查不等价的配对。实际边输入、嵌入、伪力和运动均改变，重建输入与从头构建一致。真实预测闭环从 k=0 运行至 k=2 重建并再更新。替换评价真值 2 条为 0 条，预测输出逐字节一致。早期非确定性试验曾未通过，保留在 checks/accept_attempt*.json，正式阶段已启用确定性计算。样本 2 和 43 的批量检查含质量 1、普通和低秩片段，跨样本边为零，批量与单例运动最大差 1.61×10⁻⁶。完整轨迹在不同批量下仍可能因 FP32 路径不同而分叉，随机流不随调度变化。


## 仅供离线评价的化学标签

运动、终态读出与分片写完后，report.py 才取已封存评估布局的 domains 和 witness。逐 ID 核对片段键、端点对、模板选项与索引顺序。domains 在独立审计的 oracle.py 中按两端键类型和化学环境编码构建。template_evaluable 是选中的参考真边中存在该集合的条数，template_hits 是其中选项落入集合的条数。该量不评估虚拟端点的三维方向精度。full_joint_reference 要求全体真边均有化学模板且存在联合分配见证。未向运动、选择器、Oracle 模板选择或终态 decoder_D 提供这些标签。原索引命中和该化学标签均不做逐边对称替换。
