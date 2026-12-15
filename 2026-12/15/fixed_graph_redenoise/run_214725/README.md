# SigmaDesign v5 固定预测图重跑实验

[中文报告](REPORT_ZH.md) · [详细分析](DETAILS_ZH.md) · [结果压缩包](RESULTS_214725.zip) · [复现与版本](REPRODUCE.md)

在 128 个开发父体、每个 3 个种子的配对试验中，固定图重跑通过 160/384，官方采样配方动态选图通过 162/384，同图起步再更新通过 163/384。完整组装通过率的配对差异区间均跨零。

- [逐轨迹](PER_TRAJECTORY_RESULTS.csv) · [汇总](SUMMARY.csv) · [配对区间](PAIRED.csv) · [组间变化](TRANSITIONS.csv) · [失败分解](MECHANISM.csv) · [耗时](PERFORMANCE.csv)
- [SDF 文件](structures/) · [SMILES 与状态](structures/SMILES.csv) · [端点和模板](structures/CONNECTIONS.csv) · [坐标和图](structures/GRAPHS.jsonl.gz)
- [清单](INPUT_MANIFEST.csv) · [冻结协议](PROTOCOL.json) · [接口与输出验证](checks/verification.json) · [推理代码](code/)

共 1,536 条主对照任务，1,378 份主实验结构。参考端点诊断 REF25 共 384 条，单独导出 354 份结构。失败保留在计划分母。结构包含未通过质量检查的实际输出。REF25 仅供诊断。

公开结果已去除服务器标识、绝对路径与进程信息，未附权重、原始参考配体、输入缓存或内部运行日志。下载压缩包解压后在目录内执行以下命令即可复核。

```bash
sha256sum -c ARTIFACTS.sha256
python3 verify_public.py
```
