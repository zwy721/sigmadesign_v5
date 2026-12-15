> 下文的命令记录原始服务器流程。公开副本省略路径中的 experiments，移除了私有资产、权重、机器路径和进程信息。公开版不能直接恢复服务器训练。仅复算结果可在本目录执行 `python3 analysis/verify_results.py`，然后执行 `sha256sum -c ARTIFACTS.sha256`。脚本可以直接读压缩文件。原实验的内部锁文件和 SERVER_ARTIFACTS.sha256 记录原服务器字节，不能用于验证已脱敏副本。

# 执行与复核

从 SigmaDesign v5 仓库根目录运行。使用已授权的物理 GPU 7，启动脚本按设备 UUID 映射为进程内 cuda:0，实测 UUID 和 CUDA 张量验证见 `checks/device.json`。这是自定义实验，固定 GPU 作业入口不接受这组脚本。需要服务器原有授权和依赖。不要在 GPU 被另一任务占用时启动。仅本轮目录使用排他锁。

```bash
R=experiments/2026-12/15/connection_correction_next/run_132319
bash "$R/start.sh" run
```

已完成冻结、回归和排名域检查的目录可直接使用上面一条启动命令。若 C0 采集未完成，会先补齐相同批次和 RNG。实测另起常驻会话先运行 collect，再将 run 排队，命令及 PID 在 `logs/commands.log` 中，排他锁按本轮隔离。

```bash
bash "$R/start.sh" resume
```

断点入口重新核验源码、启动器、冻结协议、分组、守卫和已提交状态。训练从最后一个完整 1,000 步检查点恢复优化器、随机状态和数据游标，未完成批段保留 partial 日志。固定分段的输入、来源和校验值见 `plans/`、`state_index/`、`models/<arm>/`。既有完整轨迹不重抽，缺失轨迹按原共同批重算。严禁清除 STOP 锁来掩盖故障。如果存在运动异常，运行 `bash "$R/start.sh" diagnose`，诊断不会撤掉锁。已结束的运行不会重训，不会重开留出，预算基于原绝对截止时间。

## 原始执行顺序

全新复现实验须在同一服务器、同层级、独立目录进行。只复制 `code/`、`start.sh` 和输入依赖的 `ASSETS.json`、`CONFIG_FROZEN.yaml`、`GEOMETRY_GUARDS.json`、`train_manifest.csv`。保留上一轮 run_002233 和原生采样实验的依赖。新运行应在冻结前把 `code/data.py` 的 start 设为新开跑的 Unix 秒，按新的设备与实际时间重新生成协议。原运行绝对时间和文件签名不应改写。首轮 setup 依次为 probe、freeze、regress，然后在启动脚本相同的 Python 路径下运行 competition.py，再运行 run。如需单独准备排名域，使用下列 CPU 命令。

```bash
export OUT="$PWD/$R"
eval "$(sed -n '5,12p' "$OUT/start.sh")"
export CUDA_VISIBLE_DEVICES=""
"$P" -B "$OUT/code/competition.py"
"$P" -B "$OUT/code/check_schedule.py"
"$P" -B "$OUT/code/verify.py"
```

## 独立检查

```bash
bash "$R/start.sh" report
bash "$R/start.sh" chemistry
```

report 在 CPU 上重新核对 SHA、每步 t/dt/噪声、计划分母、物理读出和训练流，再导出 CSV 与检查点索引。chemistry 按相同批次比较上轮和本轮训练集 C0。原始训练状态、特征缓存及大体积 checkpoint 保留在本地。中文结论以实际执行后的 `RESULTS_ZH.md` 为准。

- `PROGRESS.json` 是进度快照，`WORKFLOW.json` 是阶段游标，`logs/budget.jsonl` 和 `logs/performance.jsonl` 记录预算决策和实测吞吐。
- `PER_TRAJECTORY_RESULTS.csv` 每条实际轨迹只存一行，a/b/c 列在同一终态计算。原始明细在 `samples/<source>/<id>_<seed>.json`，训练与固定诊断另有 .pt 状态。
- `SUMMARY.csv` 以 trial 区分面板和检查点，主比较筛选 multi、c。不可相加 32、64、128 嵌套开发面板。配对区间见 `PAIRED.csv`，分层见 `STRATA.csv`。
- `OFFLINE.csv` 包含每千步诊断。各时点和聚合桶有重叠。逐状态预测和相对编辑数见 `offline/<step>/*_states.csv`。连接和排序准确率为 0–1 比例。训练曲线的 rank 为未乘系数的诊断值，只有 RANK 系列将其并入总损失。
- `TRAINING_BLOCKS.csv` 逐千步汇总，`TRAINING_CURVES.csv` 每臂每步记录。曲线列 preclip 为裁剪前梯度范数，clipped 为触发标记。所有已提交检查点的 sha 和完整恢复状态见 `CHECKPOINT_INDEX.json`。
