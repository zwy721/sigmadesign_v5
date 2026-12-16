> 以下为原服务器执行记录。GitHub 按惯例省略 experiments/ 前缀，已移除本机路径和设备、进程标识。推理需要原始资产和本机配置，包括 SIGMADOCK_CHECKPOINT。原始冻结哈希仅追溯服务器版本。发布版请使用 ARTIFACTS.sha256 和 verify_public.py 复核。

# 小 t 精修复现

本次独立目录为 experiments/2026-12/16/small_t_rewind_refine/run_113534。命令从服务器 sigmadesign_v5 根目录执行。依赖原服务器 sigmadock 环境、相邻 SigmaDock 源码与冻结资产，沿用物理 0 号 A100 的指定 UUID，启动前确认该卡可用。当前工作区无法解析 Git HEAD，源文件哈希见 ENVIRONMENT.json、FROZEN.json 和 SAMPLER_LOCK.json。

## 新目录运行

```bash
set -eu
S=experiments/2026-12/16/small_t_rewind_refine/run_113534
H=experiments/2026-12/16/tree_dp_template_refresh/run_234134
R="$(dirname "$S")/run_$(date +%H%M%S)"
mkdir "$R"
mkdir -p "$R"/{logs,code,checks,samples,structures,tmp,shards}
cp "$S"/{start.sh,execute.sh} "$R/"
cp "$S"/code/*.py "$R/code/"
cp "$H"/{INPUT_MANIFEST.csv,GEOMETRY_GUARDS.json,ASSETS.json,CONFIG_FROZEN.yaml} "$R/"
bash "$R/start.sh" freeze
bash "$R/start.sh" lock FROZEN
bash "$R/start.sh" archive > "$R/logs/archive.log" 2>&1
bash "$R/start.sh" lock SAMPLER_LOCK
bash "$R/execute.sh"
bash "$R/start.sh" report > "$R/logs/report.log" 2>&1
bash "$R/start.sh" supplement > "$R/logs/supplement.log" 2>&1
python3 -B "$R/verify_public.py"
```

本轮 GPU 使用 tmux 会话 sigma5_rw_113534 运行 execute.sh。监听 PROGRESS.json、logs/session.log、logs/performance.jsonl 和 DECISIONS.md。工程回归进程退出后，单卡四个常驻进程分批执行正式推理。首轮全部结束后才判定 X2。没有训练、额外随机初始化或留出数据读取。

## 续跑与核验

同一运行目录在原进程已退出、检查通过且没有 STOP.json 时，执行 `bash "$R/execute.sh"`。已写完的批次直接跳过，未写全的批次用原样本原随机流重算。遇到 STOP.json 先检查诊断和 incidents 现场，禁止绕过门控。已有完整推理结果可用 `bash "$R/start.sh" report` 在 CPU 重导表格和结构。论文式文字和决策记录单独撰写。

- archive.py 对两份基线的原始 .pt 和 .json 核对 SHA256，逐位重建 core_A，并对照历史原始指标。需要原服务器的 run_234134/samples。源记录缺失的容量冲突无终态，按失败处理。run_132319 的隔离片段与蛋白输入用于推理，导出原坐标系时才读取开发记录的蛋白原点和坐标轴。
- pathway.py 和 rewind.py 调用原生 move.advance、assess.quality 与固定端点 tree_dp。保留原网格绝对下标。SDE 前向种子使用 rewind_forward 命名流，逆向使用原命名流。X2 复用同一下标和外生随机流，以入选的第一轮结果为起点。
- runner.py 负责工程门控、分批、OOM 对半拆分及断点。checks/gate.json 为 X2 的冻结规则计算结果。archive.py 的 metrics 为所有主检查字段。report.py 负责重新计分、输出、配对与回读，analysis_io.py 复用上一轮的导出和父体 Bootstrap。checks/verification.json 为最终核验。
- SUMMARY.csv 和 PAIRED.csv 的 raw 为归档对照和无条件精修，symmetric_zero 配对将原基线断连也置零，eligible 只保留可以精修的配对。quality 和 nonbond 是两种按第一遍自检触发的离线模拟。每条保留哪个坐标见 checks/policy_choices.csv。rejudge 比较同一精修终态上不同模板的评分。clash 仅作首遍碰撞分层。PERFORMANCE.csv 的耗时仅计新增精修，X2 列的是第二次增量。原基线不新增运动。
- structures 中保留全部实际输出，包括失败结构和第一遍断连图。无可用终态的任务保留状态行。GRAPHS.jsonl.gz 保存原坐标和口袋坐标、端点和选项。SDF 为蛋白原始世界坐标系，单位 Å。表内原子索引从 0 开始，SDF 记录从 1 开始。
- 在归档目录以 `sha256sum -c ARTIFACTS.sha256` 核对发布文件。原始轨迹和中间张量保留在服务器，本次结果包不含模型、历史先验或缓存。

report 后执行 supplement.py 计算 X2 相对首遍的质心净位移和、部署策略相对原始未屏蔽归档的差值及触发预算。X2 在逐轨迹表中的 com_sum_A 以第二轮开始为参照，checks/radial_drift.csv 的 com_sum_A 则统一相对初始归档。checks/policy_budget.csv 的 X2 列只计第二次增量。verify_public.py 独立核对所有配对主指标、表格一致性和结构计数。
