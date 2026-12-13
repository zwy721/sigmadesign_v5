# SigmaDesign v5 · 共享层冻结与同端口排序对照

2026-12-13 · [中文报告](REPORT_ZH.md) · [逐档指标](METRICS.csv) · [逐例预测结果](PER_COMPLEX.csv) · [逐例配对变化](PAIRED_CHANGES.csv)

**本轮保留共同起点与原 D。** 在 128 个开发母体的三档固定噪声下，C 和 R 在 1,500 步均恢复 103/384 个组合，3,000 步分别恢复 92 和 93 个。两组都没有达到续训门槛。开发集有历史训练交叉，未完成严格独立泛化验证。

## 从 1,500 步到 3,000 步，哪些图变了

以下是开发集内同一训练臂前后两个检查点的直接比较。单元格列出复合物 ID，同一 ID 在不同噪声档分别计数。C 丢失 13 个组合、新增 2 个，R 丢失 12 个、新增 2 个。

|训练臂|噪声|前对后错|前错后对|
|---|---|---|---|
|配对 B|低|35088、73328、77324|96129、73506、35191|
|配对 B|中|19284、58941|96129|
|配对 B|高|3846、55493、83002、40493、77324|12505、15569|
|C|低|35088、73328、68576、66017、77324|70587、96129|
|C|中|80939、19284、132、58941|无|
|C|高|3846、73328、40493、77324|无|
|R|低|35088、73328、68576、77324|70587、80939|
|R|中|80939、19284、132、58941|无|
|R|高|3846、73328、40493、77324|无|

- 查看 1,500 步收益时，在 PAIRED_CHANGES.csv 选 `control=baseline`、`model=C_001500` 或 `R_001500`、`split=calibration_check`、`delta=1`。在 PER_COMPLEX.csv 用 `split + noise + id` 关联同臂 `_003000`，比较 exact、raw、D、positive 和 singles。parent 是母体编号。
- 逐步日志中的 B 对应本轮重跑的 Bnew，历史 B 只作参照。开发集用 calibration_check，100 例诊断集用 diagnostic，训练内探针用 training_probe。候选索引只在同一输入内比较。
- [按真边数分层](BY_SINGLES.csv) · [起点逐边错误归因](ERROR_ATTRIBUTION.csv) · [低噪声 66017 的分数与 D 决策](CASE_66017.json)。归因允许重叠。66017 是 R 3k 相比 C 3k 唯一多恢复的开发组合，起点也正确。

## 三份逐步训练日志

[配对 B](logs/B_training.csv) · [冻结共享层 C](logs/C_training.csv) · [同端口排序 R](logs/R_training.csv)

每臂 3,000 行。B、C 从同一份 C_training.jsonl 分臂导出，R 来自 R_training.jsonl。原始日志 SHA-256 见 [VERIFICATION.json](VERIFICATION.json) 的 totals.C.journal 和 totals.R.journal。三臂逐步输入摘要和解码器结束 RNG 已核对。

|字段|定义与来源|
|---|---|
|step、batch_ids、noise_seed|臂内步数、批内样本顺序、加噪种子。多值用竖线分隔|
|edge_ce、template_ce、total_loss|原日志中的连接 CE、模板软标签 CE 和实际总损失|
|rank_loss、rank_weight、rank_weighted|R 的原始排序损失、权重 0.1、两者乘积。B/C 未计算排序损失，原始项留空，权重和加权贡献为零|
|pairs、pairs_per_molecule|R 的批内排序对总数与逐分子数量，包含没有有效排序对的分子|
|lr_shared、lr_edge、lr_template|B/C 按步核对原日志的两个参数组，两个头共用同一学习率。R 原日志没有逐步写入学习率，按固定配置填入 0、1e-4、1e-4，并核对了 1,500 和 3,000 步优化器状态|
|grad_norm、grad_shared、grad_edge、grad_template、clip_factor|原始全局及分支裁剪前梯度范数和实际裁剪系数，lr 为零的共享层仍参与裁剪|
|positive、negative、valid_templates、learnable|批内正负例数、有效模板监督数及多模板监督数|
|template_entropy、template_kl|批内模板目标熵与 CE 减熵。R 的 KL 由记录的两项计算|

逐步复算 `edge_ce + template_ce + rank_weighted` 与记录的总损失最大绝对差小于 5×10⁻⁸。R 前、后 1,500 步的平均排序损失为 0.30719 和 0.29850，两段使用不同训练样本。

## 配置与实现入口

[实际配置](CONFIG.json) · [事前规则](DECISION_RULES.json) · [实际分支选择](DECISION.json) · [核验记录](VERIFICATION.json) · [服务器复现说明](REPRODUCE.md)

|检查内容|代码位置|
|---|---|
|合法候选、真边、软标签与不可达项|[templates.legal_options](code/labels/templates.py#L168)、[prepare_soft.assess](code/labels/prepare_soft.py#L65)、[training_labels.feasible](code/labels/training_labels.py#L25)、[connection_input.supervision](code/labels/connection_input.py#L155)、[soft_labels](code/labels/soft_labels.py)|
|原 CE、梯度路由、参数组和裁剪|[objective.connection_loss](code/training/objective.py#L10)、[paired_train.backward](code/training/paired_train.py#L29)、[joint.setup_optimizer](code/training/joint.py#L53)、[route.arm](code/training/route.py#L106)|
|同端口互斥、对称等价排除、负例挖掘与排序权重|[routing_eval.competitors](code/training/routing_eval.py#L14)、[route.ranked](code/training/route.py#L195)、[route.gate](code/training/route.py#L265)|
|固定输入、预测封存、TP/FP/FN、AP、整图同构|[capture.score_heads](code/evaluation/capture.py#L18)、[joint_eval.measure](code/evaluation/joint_eval.py#L129)、[evaluate.project](code/evaluation/evaluate.py#L11)、[evaluation.graph_recovered 与 precision_recall_curve](code/evaluation/evaluation.py#L32)|
|候选顺序与原 D 回看、接受或拒绝|[capture_frozen.check_protocol](code/evaluation/capture_frozen.py#L19)、[choose.problems](code/evaluation/choose.py)、[logit_d.repair](code/evaluation/logit_d.py#L63)、[logit_d.decode](code/evaluation/logit_d.py#L183)|

代码按审阅主题分组，保留原始函数和工程导入路径。本轮实际使用 logit_d 的原 D，未执行 routing_eval 中的 D+。此批次不包含完整运行环境、模型权重、优化器、冻结特征或原始 CrossDocked 数据。报告中仅本地存在的附件已标注，服务器绝对路径已替换为环境变量。
