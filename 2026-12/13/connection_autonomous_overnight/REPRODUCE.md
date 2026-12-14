# 本次运行与复核记录

以下命令在本机 sigmadesign_v5 根目录执行。归档按 12 月 13 日建档，实际驱动在 12 月 14 日启动。`runs/connection_autonomous_overnight_20261213_235704` 指向本实验的 runs 目录。需要本机已有的上一轮封存分数、训练状态、原始数据、模型、缓存及 v4/v5 工程代码。来源见 [SOURCE.json](SOURCE.json)、[SOURCE_CHECKPOINTS.json](SOURCE_CHECKPOINTS.json) 和 [PROTOCOL.json](PROTOCOL.json)。

## 启动与自动恢复

```bash
tmux new-session -d -P -F '#{session_name} #{pane_pid}' -s sigma5_auto_overnight -c ${PROJECT_ROOT} 'exec bash experiments/2026-12/13/connection_autonomous_overnight/scripts/runner.sh'
```

runner.sh 设置工作目录、GPU、线程、依赖路径、文件锁并启动 supervisor.py。其 PID 为 691849。该入口读取已有状态和原截止时间。完成态会退出，不能用它覆盖本轮结果。

驱动在同一环境内使用以下子进程命令启动阶段计算、恢复和评价。请保留总驱动的锁和预算控制，以下两行只记录内部调用。

```bash
${HOME}/anaconda3/envs/sigmadock/bin/python -B -u ${PROJECT_ROOT}/experiments/2026-12/13/connection_autonomous_overnight/scripts/worker.py
${HOME}/anaconda3/envs/sigmadock/bin/python -B -u ${PROJECT_ROOT}/experiments/2026-12/13/connection_autonomous_overnight/scripts/summarize.py
```

worker 的首个进程为 691858。修正归档路径后，驱动于 00:05:51 重试预检，进程 693999。修正诊断标记读取后，于 00:08:24 重试阶段 A，进程 702217。恢复使用原封存预测，接着完成复验、短训、长测。01:06:46 启动初版报告进程 780686。详见 [恢复记录](RECOVERY.json) 与 [决策日志](DECISIONS.jsonl)。两次都是阶段恢复。训练从 C1.5k 恢复了优化器、采样与随机状态，没有发生训练中断，未实测中途掉电恢复。

## 选定后 CPU 复核

以下两条分别生成一致全图映射指标，以及核对训练重放、源文件、预测封存、约束预算和逐例汇总。不会重新选择模型。

```bash
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:../sigmadesign_v4/upstream/SigmaDock/src:../sigmadesign_v4 ${HOME}/anaconda3/envs/sigmadock/bin/python -B experiments/2026-12/13/connection_autonomous_overnight/scripts/symmetry.py
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 ${HOME}/anaconda3/envs/sigmadock/bin/python -B experiments/2026-12/13/connection_autonomous_overnight/scripts/verify_night.py
```

## 复核配对变化和整图错误类型

在审阅目录中执行以下命令。仅需 Python 标准库、PER_COMPLEX.csv 或其 gzip 文件和 SYMMETRY_CASES.csv。会重新生成配对分层、原救回案例复验、逐复合物长测和错误类型四张表。

```bash
python3 -B scripts/paired_audit.py
```

审阅包对本机路径作了占位替换。所有源文件和检查点摘要对应原服务器文件。包内文件的哈希以 SHA256SUMS 为准。
