# SigmaDesign v5 原生条件反馈验证 · 2026-12-14

[中文报告](REPORT_ZH.md) · [原生条件契约](NATIVE_CONDITION_CONTRACT.md) · [接口验收](INTERFACE_CHECK.json) · [GPU 实测](PERFORMANCE.md) · [复核与复现](REPRODUCE.md)

**预测端口与 dummy 能影响 SigmaDock 的刚体运动。每两步刷新一次连接，未观察到完整组装成功率提高。** 两个预测组都用相同的终态读出，按 60 个多片段复合物、58 个父分子和 3 个种子配对。

| 运动条件 | 成功 | 原始组装成功率 |
|---|---:|---:|
| 固定预测 | 75/180 | 41.67% |
| 动态刷新 | 71/180 | 39.44% |

动态组独赢 18 对、独输 22 对。配对差异 −2.22 个百分点，父分子聚类 95% 区间 [−10.73, +5.82]。Oracle 仅作几何校验。开发集、单片段结果及全部 7 条构图中断单列，主分析保留失败。

## 结果与轨迹

- [汇总与分层](SUMMARY.csv) · [逐轨迹结果](PER_TRAJECTORY_RESULTS.csv) · [逐步条件图和终读](CONDITION_TRACE.jsonl) · [配对诊断](checks/main_diagnostics.json)
- [冻结配置](CONFIG_FROZEN.yaml) · [输入清单](INPUT_MANIFEST.csv) · [任务清单](TASKS.csv) · [开发验证](DEVELOPMENT.json) · [并行短测](BENCHMARK.json)
- [权重及片段库哈希](ASSETS.json) · [运行环境](ENVIRONMENT.json) · [源码](scripts/) · [公开文件校验和](SHA256SUMS)

较大的 CSV 和 JSONL 请下载后查看。完整逐步记录含 11,229 次运动、659 条终态和 7 次中断。用同一个 id、seed、arm 和 k 追踪各步。请下载下方任一示例的 view.html 并用浏览器在本地打开。每个页面自带数据，可旋转三组结构、切换帧和查看逐边目标偏差。同目录另有 trajectory.json 和 terminal.sdf。

[动态独赢](examples/dynamic_win_004_46703/view.html) · [动态独输](examples/dynamic_loss_011_46703/view.html) · [均通过](examples/both_succeeded_004_14317/view.html) · [均失败](examples/both_failed_011_14317/view.html)

## 无 GPU 复核

在本目录运行 `python3 -B check_results.py`。只需要 Python 标准库。该脚本核验公开文件哈希、任务和事件完整性，再用组成指标复算主分母、配对胜负和百分点差异。模型运行需本地冻结资产与上游环境，详见[复现说明](REPRODUCE.md)。
