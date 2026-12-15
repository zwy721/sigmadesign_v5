# SigmaDesign v5 · 真实轨迹回放与三维组装

[结果分析与新增分层](analysis/ANALYSIS_ZH.md) · [完整中文报告](REPORT_ZH.md) · [核心汇总](SUMMARY.csv) · [配对区间](PAIRED.csv) · [决策过程](DECISIONS.md)

**结论是保留 C0，未启动长训。** 已知片段身份和数量，使用原生 SigmaDock 先验和条件图。每支先后完成 3 次从 C0 重开的 3,000 步短训，累计 9,000 步。开发扩样一次、修正两次，均未达到预登记晋级门槛。`STOPPED_AFTER_BOUNDED_REPAIR` 表示按规则停止追加训练。最终留出评估已完整执行。

|正式留出组|原始组装成功|去掉模板目标和方向判定后的通过数|构图失败|
|---|---:|---:|---:|
|原模型 C0，动态|305/768 (39.71%)|364|34|
|参考加噪 A，动态|291/768 (37.89%)|352|36|
|含 25% 回放 B，动态|308/768 (40.10%)|349|40|
|同一 B，固定|306/768 (39.84%)|347|14|

B 动态相对 A 的差为 **+2.21 个百分点**，按 256 个父分子整簇重采样的 95% 区间为 [−1.17, +5.73]。同一 B 的动态刷新相对固定预测为 **+0.26 个百分点**，区间 [−3.26, +3.78]。两项收益证据均不足。新增的[按片段数分层](analysis/PAIRED_BY_FRAGMENT_COUNT.csv)是留出后描述分析，没有用于训练、晋级或选择检查点。

## 在 CPU 上复核

进入本目录，使用 Python 3 和 NumPy。无需模型、原始分子库或 GPU。

```bash
sha256sum -c ARTIFACTS.sha256
python3 analysis/verify_results.py
```

脚本从逐轨迹表重算正式终点、按父分子配对区间和分层，交叉检查同帧离线计数、各阶段位移门槛和告警。只读运行不更新权重。完整的服务器流程及依赖见[复现说明](REPRODUCE.md)。

## 数据索引

|要检查的内容|文件|
|---|---|
|冻结条件、数据隔离和测试前锁定|[协议](PROTOCOL.json) · [分组](SPLITS.csv) · [训练及开发清单](train_manifest.csv) · [测试清单](test_manifest.csv) · [测试锁](TEST_LOCK.json)|
|每次实际尝试和失败分母|[全流程计数](PROGRESS_COUNTS.csv) · [训练轨迹 2,000 条](samples/train_C0/results.csv) · [开发和留出 5,760 条](PER_TRAJECTORY_RESULTS.csv)|
|最终三维组装|[正式结果](TEST_RESULTS.json) · [逐种子](BY_SEED.csv) · [配对明细](checks/holdout_pairs.csv) · [物理检查与终读翻转](checks/physical_to_joint.csv)|
|同帧纠错、模板损失|[汇总](OFFLINE.csv) · [分步](checks/offline_by_step.csv) · [r0](offline/r0_pair_03000/frames_128.csv.gz) · [r1](offline/r1_pair_03000/frames_128.csv.gz) · [r2](offline/r2_pair_03000/frames_128.csv.gz)|
|训练匹配与检查点|[18,000 行训练曲线](TRAINING_CURVES.csv) · [采样流](pair_stream.json.gz) · [实际帧覆盖](coverage.csv) · [检查点散列](checks/checkpoint_sha256.json) · [入选诊断模型](best.json)|
|远移和构图异常|[阈值](GEOMETRY_GUARDS.json) · [127,565 个运动步](analysis/MOTION_STEPS.csv.gz) · [告警](checks/warnings.csv) · [构图失败](checks/chemistry_failures.csv)|
|实现与复核|[实验源码](code/) · [核验脚本](analysis/verify_results.py) · [训练检查](checks/training_integrity.json) · [配对检查](checks/evaluation_integrity.json) · [下一步](NEXT_STEP.md)|

`dev0`、`dev1` 分别为原开发前后两批各 64 个父分子。开发首批已包含在扩样后的结果中。离线同帧表提供三种配方各自完整的 128 父分子记录。跨表主键为分组、样本 id 和 seed，离线另加 domain、k、branch。实际轨迹记录中保留所有构图异常，空白终态字段表示未产生终态。运动步表限于实际完成的运动，省去中断后不存在的步。口袋条件和已知片段组装的结果不支持直接推论全自主生成能力。

## 归档范围

本目录按仓库日期惯例对应服务器的 `experiments/2026-12/15/replay_native_overnight/run_002233/`。服务器 Git HEAD 无法读取，源文件散列和原始运行锁留作溯源。公开副本移除了机器绝对路径、设备 UUID 及进程信息。原始模型、优化器权重、隐藏特征、原始数据集、原子坐标和大体积缓存保留在服务器。

[ARTIFACTS.sha256](ARTIFACTS.sha256) 用于校验本次发布。原始运行锁和 [SERVER_ARTIFACTS.sha256](SERVER_ARTIFACTS.sha256) 记录服务器上的文件，包括未上传的权重。两者覆盖范围不同。敏感路径处理与无损压缩不改变试验的数值结果。
