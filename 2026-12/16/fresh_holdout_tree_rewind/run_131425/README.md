# SigmaDesign v5 零训练组装配对复核

[中文主报告](REPORT_ZH.md) · [详细分析](DETAILS_ZH.md) · [下载归档](RESULTS_131425.zip) · [执行与复核](REPRODUCE.md)

**自检触发方案在本面板上增加 176 条完整组装通过，暂不正式晋级。** 与指定历史面板的父体和非手性 Murcko 骨架均为零交叉，但 256 个父体均命中 C0 早期训练日志。未命中子集为空，无法验证该子集的泛化增益。[隔离检查](checks/split_integrity.json) · [训练暴露复查](checks/exposure_replication.json)

|方案|physical|完整组装通过|完整通过率|
|---|---:|---:|---:|
|OLD18_ORIG|295|250|32.55%|
|OLD18_TREE|418|371|48.31%|
|OLD18_TREE_RW_UNCOND|461|403|52.47%|
|OLD18_TREE_RW_TRIG|481|426|55.47%|

每行包含 256 个父体 × 3 个种子，共 768 条。TRIG 是使用同批精修终态模拟的部署规则。相较 ORIG，完整通过率增加 22.92 个百分点，父体聚类 95% 区间为 [18.88, 27.08]。N ≥ 7 时从 10/234 增至 69/234。

- [汇总](SUMMARY.csv) · [配对差与区间](PAIRED.csv) · [逐轨迹结果](PER_TRAJECTORY_RESULTS.csv) · [转化](TRANSITIONS.csv) · [机理](MECHANISM.csv) · [耗时](PERFORMANCE.csv)
- [留出清单](test_manifest.csv) · [协议](PROTOCOL.json) · [决策日志](DECISIONS.md) · [推理与统计代码](code/) · [工程验收](checks/engineering.json)
- [碰撞分层](checks/clash_severity_transitions.csv) · [漂移](checks/radial_drift.csv) · [断连分量](checks/closed_components.csv) · [核验结果](checks/additional_verification.json)
- [四组 SDF 文件](structures/) · [SMILES 与状态](structures/SMILES.csv) · [连接与模板](structures/CONNECTIONS.csv) · [坐标和图](structures/GRAPHS.jsonl.gz) · [磁盘回读](checks/sdf_roundtrip.json)

2,994 条导出记录包含复用和质量未通过的结构。公开版移除了服务器路径、GPU UUID、进程编号、内部日志、权重和运行缓存。原始锁文件保留服务器上的哈希证据，脱敏文件的哈希会与原锁不同。请使用 [ARTIFACTS.sha256](ARTIFACTS.sha256) 校验公开文件，使用 [RESULTS_131425.sha256](RESULTS_131425.sha256) 校验压缩包。离线汇总可由逐轨迹结果复核，完整重放需要服务器本地资产与分片。
