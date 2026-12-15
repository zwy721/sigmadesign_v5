> 本文记录原服务器执行步骤。公开归档路径少一层 experiments，包含脱敏元数据，缺少私有模型资产和运行缓存。只复核本轮数据时，在当前目录执行 `python3 analysis/verify_results.py`，用 `sha256sum -c ARTIFACTS.sha256` 校验公开副本。原 DELIVERABLES.sha256 以 SERVER_ARTIFACTS.sha256 留档，不用于验证公开副本。

# 冻结 C0 真实状态训练实验

在仓库根目录使用服务器原有 sigmadock 环境。GPU_JOBS.md 中的固定启动器没有这一套自定义协议。本轮使用获批的独立入口，CUDA_VISIBLE_DEVICES 由物理 7 的当前 UUID 解析，和 PROTOCOL.json 中的获配 UUID 一致才执行。仅使用进程内 cuda:0。训练不调用旧任务的 resume。

## 本轮入口

从已封存的协议、输入和回归结果开始执行。启动命令为

```bash
bash experiments/2026-12/15/replay_native_overnight/run_002233/start.sh run
```

断点续跑命令为

```bash
bash experiments/2026-12/15/replay_native_overnight/run_002233/start.sh resume
```

两条命令都遵守本轮绝对截止时间 2026-12-15 08:22:33 +0800，训练最迟 07:22:33 截止。run 可在本次 collect 持锁时排队。resume 遇到已有进程持锁即退出。请勿在同一运行目录启动两个监督进程。本次已经由 tmux 会话 sigma5_replay_002233 接续，采集阶段由独立进程持锁。STATUS.json 为各阶段进度，日志见 logs/commands.log、logs/collect.log、logs/run.log、logs/resume.log。系统发给本实验的进程号只反映记录时刻。

- 只读汇总可用 `bash experiments/2026-12/15/replay_native_overnight/run_002233/start.sh report`，无需 GPU 或重新训练。该命令只从本实验产物重新生成报告和汇总 CSV。
- 对已记录构图失败复核可用 `bash experiments/2026-12/15/replay_native_overnight/run_002233/start.sh chemistry`。随后重新生成报告。
- 仅在已有 STOP.json 时，可按获准 GPU 入口执行 `bash experiments/2026-12/15/replay_native_overnight/run_002233/start.sh diagnose`，读取 failure.pt 及原批次恢复模型，用相同随机流和时间网格重放，不清除停止标志。先查单位、顺序与映射，再核对原生时间和步进，最后核对条件与模型。未解决前不再进入训练。
- 已完成测试的目录重复执行只生成报告。超过绝对时间、存在严重故障或哈希不符时禁止从头覆盖。

## 从空目录复现

此处记录实际先后次序，原运行目录已冻结。要独立复验须用同层新的空运行目录，复制 code/、run.sh 和 start.sh。重新分配绝对起点和截止时间，保留本轮 seed、数据分组和预算，并检查当时获配设备。新的起止时间会使协议散列改变，严禁混用缓存。

1. 先写 STATUS.json（至少含 state 为 RUNNING），按顺序用新目录的 start.sh 执行 probe、freeze、prepare、regress。原始执行在先行 run.sh 上完成初始化，start.sh 保留相同的动作和 PYTHONPATH。freeze 在选定样本列表后、任何新采样前写 PROTOCOL.json。prepare 只物化训练和开发输入。regress 在旧案例检查接口和原生运动、保存 GEOMETRY_GUARDS.json，并校验 R3 积分及原 advance 的数值。
2. 运行 start.sh collect 或直接运行 start.sh run。前者只采训练 C0。后者会补齐缺少的冻结批次并继续。轨迹首个严重运动异常由 STOP.json 锁定，保留失败现场。普通 RDKit 条件构图异常按失败记录，不继续推进。没有有效帧的轨迹仍留在原清单。
3. code/night.py 单向推进工作流。输入校验见 FROZEN.json、SAMPLER.json、TRAIN_LOCK.json。锚点时间、样本和随机种子在 PROTOCOL.json。已知训练标签的上游指纹在 label_manifest，实际提取的原始记录、输入视图和监督散列见 SPLITS.csv、train_manifest.csv 和解封后生成的 test_manifest.csv。
4. code/learn.py 每步取两个不同父分子，每父两份同时间状态。A 使用两个独立噪声，B 共享第一份并按锁定比例替换第二份。pair_stream.json 由打乱的父分子周期、阶段轮转和相应可用帧建立。参数见 models/r*/parameters.json。优化按分子均衡原连接 CE 加模板软 CE，梯度仅经过实际开放的参数。曲线同时记录父分子样本、种子、步号、时间和特征键。
5. code/roll.py 和 engine.py 使用同一个原生入口。实原子视图只取片段身份、顺序、口袋与当前位姿。运动视图经旧 native.select/build 编码暂定图、合法联合模板和 dummy。位姿状态 T 以原生单位落盘，place 只乘一次 2.7 转回 Å。参考前向加噪先将 T0 除以 2.7，t 与实际 pre-refresh 一致。两者均不使用位姿图的条件特征训练。R/T、body ID、step、seed、版本、旧图和隔离的标量 h 见 samples/train_C0/*.pt 或 samples/dev*_C0/*.pt。冻结特征缓存键包括当前位姿、时间、输入、协议、随机流及设备。只在本次版本内复用。
6. code/offline.py 比较 C0 同帧和配对加噪，各自一次自由解码。code/metrics.py 完成同预算分支的原生闭环评价，按父分子聚类，执行冻结门槛。扩样复用已经完成的同一批次，只追加后 64 个父分子。决策和每次单变量变化先写 DECISIONS.md，再训练。可复用对照只来自同一候选的同一里程碑。若启动新配方，A/B 均从 C0 重建。
7. 成对训练的每个检查点分别原子写入，两支都成功后更新共同指针 models/r*/latest.json。完整文件包含 decoder、AdamW、cursor、step、RNG、micro 和 spec。best.json 指向经过开发评价的同预算配对，未达门槛的留档有 eligible=false。latest.json 指向最新一对。恢复会核对 SHA256、来源与数据游标。已完成的闭环批次保持原样，部分批次按原顺序重建。若 TEST_LOCK.json 已存在，只能继续已经锁定的测试，不再训练、换模型或扩样。封存测试不参与配方选择。
8. 结果留在本目录。samples/ 各分组包含逐条 JSON 和完整分组 results.csv，离线逐帧见 offline/*/frames_*.csv。checks/paired_readout.csv 可核对实际端点相同的配对。归档指标按计划分母，不把缺失帧编造成可评价状态。不删除临时状态或覆盖历史任务。

## 本轮完成后的只读复核

在原工作区保留输入、完整权重和逐步记录后，可在 CPU 执行

```bash
bash experiments/2026-12/15/replay_native_overnight/run_002233/postcheck.sh
```

该入口按顺序复核 AdamW 状态与配对样本流、单选模板步和重复 A 对照、封存测试逐步记录、判定变化和化学失败，然后重新生成汇总。它只写派生检查记录、日志和报告，不改变训练或决策文件。control.py 核对本轮特定的第 1954 步和 r0/r1 重复 A 条件。几何阈值及训练代码锁定后未变。对本轮数据的定量文字仅在本轮协议与封存结果散列匹配时载入。

报告中的配对差均以列出的第一组减第二组，单位为百分点。dev0、dev1 为同一预登记开发清单的前后两批，每批 64 个父分子。最初的 64 和扩样后的 128 不应相加。C0 的原生闭环在不同的配方之间共享。样本级错误和中断前有效帧可由分组、id、seed 和 step 回到原始 JSON/PT 核查。TEST_LOCK.json 保存测试前锁定的配方、权重和顺序。TEST_RESULTS.json 为四组正式结果。读取 best.json 必须同时检查 eligible。

原始流程保留下来的 run.sh 用作早期环境、分组与回归的来源证据。采集、训练、测试与断点续跑统一用 start.sh。最终产物可在运行目录使用 `sha256sum -c DELIVERABLES.sha256` 核查，包含报告、配置、决策、脚本、清单、检查点和成组结果。大体积逐帧特征缓存未列入该索引。
