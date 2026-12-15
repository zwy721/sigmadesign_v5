# SigmaDesign v5 ｜完整决策状态与连接纠错

[中文结果报告](RESULTS_ZH.md) · [主指标](SUMMARY.csv) · [配对区间](analysis/PAIRED_RECHECK.csv) · [终态变化](analysis/FINAL_BREAKDOWN.csv) · [离线纠错](analysis/OFFLINE_EDITS.csv) · [复现说明](REPRODUCE.md)

**新留出评估完成。** 真实初始化、固定片段、同一原生采样器和终态解码器，256 个独立父体 × 3 个种子。每组完成 768 条。

| 模型 | 绝对物理检查通过 | 完整成功 | 完整成功率 |
|---|---:|---:|---:|
| C0 | 329 | 299 | 38.93% |
| CTRL 3k | 322 | 286 | 37.24% |
| RANK 3k | 333 | 287 | 37.37% |

RANK 相对 CTRL 多 1 条完整成功，配对差 +0.13 个百分点，95% 区间 [−2.60, +2.86]。本轮未证实补齐决策时点或排序监督能稳定改善完整组装。开发面板扩样一次，修正两次，未达到长训门槛，未启动当前模型轨迹刷新。C0 作为共同起点和对照。

完整开发集、留出及三种读出在 [汇总表](SUMMARY.csv) 分开列出。使用 `population=multi` 与 `readout=c` 查看主终点。同一面板的不同读出和嵌套面板请勿相加。实验记录见 [配置](PROTOCOL.json)、[判定过程](DECISIONS.md)、[检查点索引](CHECKPOINT_INDEX.json) 和 [复核结果](analysis/VERIFICATION.json)。

在本目录运行下列命令即可从明细复核，需 Python 3 和 NumPy。

```bash
python3 analysis/verify_results.py
```


## 归档说明

[逐轨迹 CSV 压缩包](PER_TRAJECTORY_RESULTS.csv.gz) · [逐步运动 CSV 压缩包](analysis/MOTION_STEPS.csv.gz) · [每步训练曲线压缩包](TRAINING_CURVES.csv.gz) · [每千步训练汇总](TRAINING_BLOCKS.csv) · [三种读出差异](analysis/READOUT_CHANGES.csv) · [门槛及协议](PROTOCOL.json)

逐状态预测保存在 offline 下，配对输入计划及状态签名分别在 plans 和 state_index 下。大表和输入计划使用无损 gzip 压缩。仓库不包含模型权重、真实分子文件、坐标和特征缓存。绝对路径及机器身份已脱敏，训练代码用于审查原始方法。验证公开副本请使用 `sha256sum -c ARTIFACTS.sha256`。在原服务器上启动所需资源见 [复现说明](REPRODUCE.md)。
