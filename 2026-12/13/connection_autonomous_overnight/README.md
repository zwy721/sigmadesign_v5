# SigmaDesign v5 连接实验 · 2026-12-13 建档

**保留起点 + D。** 预留五组噪声全部完成，开发集恢复 504/1,920（26.25%），诊断集恢复 371/1,500（24.73%）。两组使用已有母体和新噪声。

- 起点与 C1.5k 同用 D，固定输入从 92 提升至 103，换噪声后均为 310/1,152。D+ 在起点上复验净增 4，采用门槛为 12。
- 两臂各精确续训 1,500 步。原学习率复验 286，降低学习率为 311，进入长训至少需 334。按预设规则结束训练。
- 在 ≥4 条真单键组，821 次失败中有 775 次同时漏边和多边。建议先检查 13 个丢图案例中的整图等价解可达性及模型打分。

[按单键数配对复验](PAIRED_BY_SINGLES.csv) · [原救回案例复验](FIXED_GAINS_RETEST.csv) · [长测失败类型](FINAL_ERROR_PROFILE.csv) · [逐复合物长测](FINAL_BY_COMPLEX.csv)

[完整报告](REPORT_ZH.md) · [逐档指标](METRICS.csv) · [分层](STRATA.csv) · [一致映射](SYMMETRY.csv) · [四例分析](FOUR_CASE_COUNTERFACTUAL.csv)

[开发选择](B_SELECTION.json) · [短训](SHORT_SELECTION.json) · [最终权重](FINAL_SELECTION.json) · [核验](VERIFICATION.json) · [复现](REPRODUCE.md)

逐例预测、配对变化、错误归因与搜索记录分别见 PER_COMPLEX、PAIRED_CHANGES、ERROR_ATTRIBUTION、SEARCH 四张表。训练日志见 [H](H_steps.csv) 和 [Hslow](Hslow_steps.csv)。审阅材料不含权重、优化器、冻结特征和原始数据。

### GitHub 审阅数据

[逐例预测](PER_COMPLEX.csv) · [逐例配对变化](PAIRED_CHANGES.csv) · [逐边归因](ERROR_ATTRIBUTION.csv) · [搜索统计](SEARCH.csv) · [逐例一致映射](SYMMETRY_CASES.csv) · [训练起点与历史对照](../connection_training_route/README.md)

复合物 ID、种子和噪声档共同标识一次输入。文件保留完整行，较大表可下载后查看。运行目录的 ARTIFACTS.json 和检查点路径供追溯服务器上的原始文件使用。GitHub 实际收录文件以 [SHA256SUMS](SHA256SUMS) 为准。

可在本目录运行 `python3 -B scripts/paired_audit.py` 复算四张新增表，再用 `sha256sum -c SHA256SUMS` 核对。模型训练与全量评测仍需服务器上的上游代码、数据和权重。
