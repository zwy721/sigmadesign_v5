# SigmaDesign v5 树解码与模板刷新

[中文报告](REPORT_ZH.md) · [机制分析](DETAILS_ZH.md) · [下载结果包](RESULTS_234134.zip) · [复现说明](REPRODUCE.md)

冻结 C0 与 SigmaDock EMA，在已知片段集合下对 128 个开发父体各运行 3 个种子。OLD18_TREE 完整组装质量通过 219/384，旧 OLD18 通过 169/384，配对提高 13.02 个百分点，父体聚类 95% 区间为 [7.81, 18.49]。EDM25_TREE 通过 210/384，锁端点重跑通过 211/384，差异区间跨零。未使用新留出集。

- [逐轨迹](PER_TRAJECTORY_RESULTS.csv) · [汇总](SUMMARY.csv) · [配对区间](PAIRED.csv) · [迁移](TRANSITIONS.csv) · [失败分解](MECHANISM.csv) · [耗时](PERFORMANCE.csv)
- [离线重判](OFFLINE_DIRECTION_DIAG.csv) · [阶段门控](DECISIONS.md) · [核验结果](checks/verification.json) · [协议](PROTOCOL.json) · [实现](code/)
- [结构目录](structures/) · [SMILES 与状态](structures/SMILES.csv) · [连接与模板](structures/CONNECTIONS.csv) · [完整坐标与图](structures/GRAPHS.jsonl.gz)

4,044 条记录含历史对照、参考诊断与共用坐标的 T2 读出。3,895 份结构含未通过质量门槛的输出。其余 149 条保留失败原因。参考端点、T2 和离线结果均单列。

发布版已移除本机路径、设备 UUID、进程编号和内部运行日志。未附权重、先验张量或缓存。下载并解压后，在结果目录用 Python 标准库核对主要数据和结构计数。

```bash
sha256sum -c ARTIFACTS.sha256
python3 verify_public.py
```
