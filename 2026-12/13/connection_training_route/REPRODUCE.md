# 运行与复核

> 这是原实验服务器的操作记录。公开版用环境变量 SIGMADESIGN_ROOT_V5 指代本地 v5 根目录，运行前需将它设为完整项目的绝对路径。此目录提供审阅材料，未包含训练数据、权重、完整工程和冻结特征。公开逐步日志的字段见 [目录说明](README.md)。

工作目录为 "$SIGMADESIGN_ROOT_V5"。实际训练采用以下命令，启动环境由 runner.sh 设置。运行入口和归档 runs 指向同一目录。

```bash
cd "$SIGMADESIGN_ROOT_V5"
tmux new-session -d -P -F '#{session_name} #{pane_pid}' -s sigma5_route -c "$SIGMADESIGN_ROOT_V5" 'exec bash experiments/2026-12/13/connection_training_route/scripts/runner.sh'
```

未完成且已处理明确故障时，在同一工作目录执行以下恢复命令。flock 防止并发写入，完成态直接退出。恢复从 C_latest.json 或 R_latest.json 指向的原子检查点开始，校验训练计划、数据、权重和 AdamW 状态，恢复采样位置与随机状态。暂停时间仍占原始 24 小时窗口。本次任务一轮完成，没有实机演练中断恢复。

```bash
bash experiments/2026-12/13/connection_training_route/scripts/runner.sh
```

训练结束后执行以下 CPU 核验和报告重建命令。它核对归档配对输入、冻结参数、预算、预测封存和指标，检查各阶段实际训练日志与库来源，重建本次固定结论的明细和中文报告。脚本依赖原始实验归档和同一工作区。报告中的文字分析专用于此次结果。

```bash
bash experiments/2026-12/13/connection_training_route/scripts/review.sh
```

- 训练入口自动生成初版报告与配置，离线核查补全正式报告、案例分析、历史交叉表和下一轮固定划分。PROVENANCE.json 记录启动时的版本。FILES.sha256 补充收录离线核查脚本和最终交付文件。
- 逐输入顺序和加噪种子见 PLAN.json、C_training.jsonl 和 R_training.jsonl。后两者同时保存实际坐标、旋转、平移、特征和随机状态的摘要。paired_h 保存实际冻结输出和解码器前的 RNG，配合归档数据、种子和采样顺序重放。依赖外部数据与上游冻结权重，不能只凭哈希重建。
- C_003000、Bnew_003000、R_003000 下 checkpoint.pt 可读取 decoder、optimizer、rng、sampler、step、global_updates 和 scaler。FP32 的 scaler 为 None。每 250 步轮换保存，1,500 与 3,000 单独留档。原始权重及上游各阶段由 SOURCE_CHECKPOINTS.json 和 SOURCE.json 定位。
