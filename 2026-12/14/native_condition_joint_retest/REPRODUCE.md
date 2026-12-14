# 公开数据复核与服务器复现

## 在 GitHub 检出副本复核

从仓库根目录执行以下命令。核验脚本只使用 Python 标准库，不读取私有资产，不调用网络或 GPU。

```bash
cd 2026-12/14/native_condition_joint_retest
python3 -B check_results.py
```

该脚本核对 [SHA256SUMS](SHA256SUMS) 中的公开文件，按任务逐条检查运动步骤与中断记录，再从原始终态组成项复算多片段成功数和动态减固定的配对差异。聚类区间的计算代码见 scripts/report.py 的 resample，原始独立复核数值见 [independent_totals.json](checks/independent_totals.json)。

## 发布范围

本目录包含研究报告、逐例与逐步数据、四个三组配对示例、接口和性能记录、实验代码与版本哈希。报告、汇总表、输入清单及逐步轨迹均保留原始内容。逐轨迹表只替换异常堆栈内的服务器绝对路径。公开环境与计时信息省略主机名、具体进程和 GPU UUID。ASSETS.json 使用路径占位符，权重和库的 SHA-256 未变。FROZEN.json、RUNTIME_LOCK.json 和 ENVIRONMENT.json 中的原始锁与补丁哈希用于核对服务器封存原件。公开版文件以 SHA256SUMS 为准。

GitHub 版本随附采样源码，run.sh 及 WORKTREE.diff 中的机器特定参数改从环境变量 SIGMADOCK_CHECKPOINT 和 SIGMADESIGN_GPU7_UUID 读取，仍须核对获配物理 7。完整复跑需在另一份具备冻结数据和上游依赖的完整实验工作区中进行。仅复制下方指定的源码、入口和配置，在独立空目录重新生成与该环境匹配的锁。不要在发布目录上执行 freeze 或 resume。

未发布训练权重、原始数据集、私有输入、原生依赖、IGSO 缓存、逐包断点分片及详细服务日志。正式实验还依赖原工程 experiments/2026-12 中的独立审计、连接解码及冻结资产，以及上一轮封存的 inputs。下文的 report、verify、resume 命令和 ARTIFACTS.sha256 均指原服务器归档，独立公开核验使用本页首条命令。

## 已跑目录

在服务器的 sigmadesign_v5 根目录执行。以下操作只读正式采样分片，不申请 GPU。首条重建结果表、轨迹、配对示例、检查摘要及耗时表，次条独立复核。两者会追加命令日志。中文结论、契约和本说明由人工撰写，重新采样后需根据新结果核对其中的数字。

```bash
bash 2026-12/14/native_condition_joint_retest/run.sh report
bash 2026-12/14/native_condition_joint_retest/run.sh verify
```

已冻结、通过 GPU 验收和短测的工作目录若因外部原因中断，可以在获批后执行以下命令。完整的 json 分片会跳过，包括已登记的条件失败。只有 pt 的配对包补跑 CPU 评价。没有 pt 的包由共同先验和具名随机流从头恢复。最小恢复粒度为一个样本和一个 seed 的三组配对包。请保留基准、开发门控文件和 logs 下的计时记录。flock 避免并发写同一目录。

```bash
bash 2026-12/14/native_condition_joint_retest/run.sh resume
bash 2026-12/14/native_condition_joint_retest/run.sh report
```

## 从头运行

使用独立的完整工作区副本，保留同名相邻 sigmadesign_v4、片段库和绝对路径下的 checkpoint。先从交付目录复制 run.sh、scripts/ 与 CONFIG_FROZEN.yaml 至新工作区下的同名空目录。也可在没有本轮新增源码的副本中应用 WORKTREE.diff。不要在存档上清空分片或覆盖锁。保留上一轮的独立封存输入、清单及其冻结文件。首次初始化和执行命令如下。

```bash
set -eu
D=2026-12/14/native_condition_joint_retest
E=2026-12/14/joint_docking_connection_validation
test ! -e "$D/FROZEN.json"
mkdir -p "$D"/{checks,logs,tmp,shards,examples,benchmark}
cp -a "$E/igso_cache" "$D/"
bash 2026-12/14/native_condition_joint_retest/run.sh probe
bash 2026-12/14/native_condition_joint_retest/run.sh freeze
bash 2026-12/14/native_condition_joint_retest/run.sh accept
bash 2026-12/14/native_condition_joint_retest/run.sh bench
bash 2026-12/14/native_condition_joint_retest/run.sh run
bash 2026-12/14/native_condition_joint_retest/run.sh report
```

- 新入口沿用 GPU_JOBS.md 对未注册脚本的常规审批流程。固定启动器没有这个实验定义。probe、accept、bench、run、resume 需要本机 GPU 执行授权。run.sh 按物理 7 查询 UUID 并核对本次卡号，CUDA 只暴露这一张卡，进程内逻辑号为 0。卡的 UUID 不一致会退出。不要把物理序号再次传给已经做了单卡映射的进程。
- 使用 $HOME/anaconda3/envs/sigmadock/bin/python 与服务器实际源码。ENVIRONMENT.json、ASSETS.json 和 SOURCE_COMPARISON.csv 记录版本和路径。FROZEN.json 锁住输入、计划和配置，RUNTIME_LOCK.json 锁住采样与评价源文件。离线汇总脚本 report.py、verify.py 及 viewer.html 单独随源码补丁和交付哈希封存。配置文件是可直接由 JSON 解析的 YAML。旧实验只提供输入及 IGSO 缓存，不加载其输出轨迹或成绩。
- freeze.py 检查 303 个既有源码条目、冻结资产、输入、参考布局和开发父分子排除。accept.py 在同一进程验证真实模型前向、边目标、非等价替换、零重置、真值隔离与低秩批量处理。可选的 cpu-check 无法解锁正式推断。schedule.py 先短测，再按 BENCHMARK.json 的最快合格配置运行 90 条开发轨迹。开发未过门控将停止。主评估为 576 条。运行记录在 logs/commands.log 和 logs 下各阶段日志。
- core.py、native.py、move.py 和 trajectory.py 分别负责预测视图、原生条件编译、运动、配对采样。assess.py 和 postprocess.py 负责 Oracle 端点提供以及终态读出和评价。sha256sum -c ARTIFACTS.sha256 可在归档工作区根目录检查交付文件，命令日志不参与校验。离线 report 重新生成后可再运行 verify。新主机、重跑时的分桶与并行度可能改变浮点结果，尤其是动态离散选择。
- 分片索引为三位 id、下划线与 seed。每个 pt 保存原始三组状态、少量全坐标检查点和最后读出 logits，每个 json 保存逐轨迹指标和逐步记录。CONDITION_TRACE.jsonl 以 id、seed、arm、k 为键。第 0 至 16 步为运动前输入及相同端点运动后误差，第 17 步是终态，aborted 为真表示条件中断。四类配对轨迹在 examples/index.json，直接本地打开各自 view.html 即可旋转、切帧和检查逐边偏差。terminal.sdf 仅含实原子，依次为 Oracle 条件、固定条件和读出、动态条件和读出。
