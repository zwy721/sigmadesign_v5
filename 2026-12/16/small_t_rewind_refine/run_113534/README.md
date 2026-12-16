# SigmaDesign v5 小 t 无噪回拨精修

[中文报告](REPORT_ZH.md) · [详细分析](DETAILS_ZH.md) · [下载结果包](RESULTS_113534.zip) · [复现与核验](REPRODUCE.md)

用 [run_234134](../../tree_dp_template_refresh/run_234134/) 封存的终态位姿，在 128 个开发父体、每个 3 个种子上验证固定树端点后的零训练精修。所有对照保留 384 条计划分母。

|方式|physical 通过|完整组装通过|
|---|---:|---:|
|OLD18_TREE 首遍|235|219|
|无条件精修一次 T27|259|237|
|无条件精修两次 T27|256|235|
|只对完整检查失败的连通树触发一次 T27，离线模拟|265|246|

无条件 T27 修好 27 条，推坏 9 条，完整通过率增加 4.69 个百分点，父体聚类 95% 区间为 [1.56, 8.07]。首遍有 43 条断连，其中 21 条单独通过非键检查。在可精修的 341 对中，T27 消除 28 条非键碰撞，新增 8 条。触发策略尚需新留出集验证。

- [汇总](SUMMARY.csv) · [配对差](PAIRED.csv) · [逐轨迹](PER_TRAJECTORY_RESULTS.csv) · [转化](TRANSITIONS.csv) · [机制](MECHANISM.csv) · [耗时](PERFORMANCE.csv)
- [碰撞分层](checks/clash_severity_transitions.csv) · [径向漂移](checks/radial_drift.csv) · [触发与回退](checks/policy_choices.csv) · [第二轮门控](checks/gate.json)
- [SDF](structures/) · [SMILES 与状态](structures/SMILES.csv) · [连接与模板](structures/CONNECTIONS.csv) · [坐标与图](structures/GRAPHS.jsonl.gz)
- [协议](PROTOCOL.json) · [核验记录](checks/verification.json) · [代码](code/)

3,840 条记录含归档基线与参考诊断。3,613 份导出结构含未通过质量检查的实际输出。发布版移除了本机路径、设备 UUID、进程编号和内部运行日志。未附模型权重、缓存与原始轨迹张量。

解压后在目录内执行以下命令，可用 Python 标准库核对表格和结构计数。

```bash
sha256sum -c ARTIFACTS.sha256
python3 verify_public.py
```
