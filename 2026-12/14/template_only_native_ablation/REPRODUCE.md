# 在原服务器复现

从 sigmadesign_v5 工作区根目录运行。使用已授权的自定义冻结推断入口，只有 probe、check、run 和 resume 需要物理 GPU 7。本机 sigmadesign-gpu 的预设任务没有这个消融，不能用预设训练任务替代。调度器通过 nvidia-smi 查物理 7 的 UUID，并与基线核对，进程内使用 cuda:0。

**启动命令**

```bash
bash 2026-12/14/template_only_native_ablation/run.sh probe && bash 2026-12/14/template_only_native_ablation/run.sh run
```

**断点续跑**

```bash
bash 2026-12/14/template_only_native_ablation/run.sh resume
```

- 入口自动冻结或核验清单和配置。没有 INTERFACE_CHECK.json 时先执行 GPU 专项检查。只有通过检查才运行开发面板，再通过开发门控运行主面板。原始命令见 [logs/commands.log](logs/commands.log)，本次另行执行了 freeze、cpu-check 和 check。
- 使用同一目录的文件锁。每个 id 和 seed 对应三组打包的 shards/NNN_SEED.pt 及原子写入的 .json。已有 .json 的组合跳过，计入的构图失败也已完成处理。重新执行不会为这些组合重采样。只有未完成组合继续执行，稳定随机流不依赖任务顺序。OOM 时降低批量，保留原任务和步数。
- 正式目录保留历史分片。要从零重放，在独立的工作区副本中保留相同服务器资产和原基线，只放本消融的 scripts、run.sh、CONFIG_FROZEN.yaml，保留同级目录结构后运行启动命令。工作区路径是 BASELINE.json 的一部分，完整复制锁文件到另一绝对路径时核验会报错。不要删除本轮分片或改动历史清单。
- 使用 $HOME/anaconda3/envs/sigmadock/bin/python、相邻 ../sigmadesign_v4 的 SigmaDock 源码、原生条件基线脚本及 igso_cache、已封存输入和历史分片。模型及片段库的服务器路径和 SHA-256 见 [ASSETS.json](ASSETS.json)。输入和评价布局分别由 INPUT_MANIFEST.csv 的 input_sha 和 eval_sha 校验。权重、片段库和大型缓存不随结果上传。离开本机需要先提供相同资产。
- [ENVIRONMENT.json](ENVIRONMENT.json) 记录 Python、依赖版本、GPU 映射与模型。四个常驻 GPU worker，图批上限 4，3600 节点、30000 边，共享 4 个 CPU 后处理进程。三个 seed 共用原生先验、时间网格和命名噪声。反复运行可能因浮点批次路径出现微小差异。历史比较逐项记录了状态和结果差异。

## 离线重新汇总和检查

```bash
bash 2026-12/14/template_only_native_ablation/run.sh report
bash 2026-12/14/template_only_native_ablation/run.sh verify
```

report 从本轮分片汇总表格、轨迹和示例，历史对照需同机原基线的 shards。verify 对照冻结哈希、原始分片、逐步记录、成对计数及示例坐标。两项均不调用模型。中文报告是对固定结果的解读，离线汇总不会自动改写其结论。校验中还使用父分子重复抽取次数独立复算 8 个主面板配对区间。若已安装 Node.js，可用 `node 2026-12/14/template_only_native_ablation/checks/verify_views.js` 模拟三组示例的六帧切换并检查绘图和表格。交付快照包含固定结果、脚本和正式调度日志，跳过会持续追加的命令日志、临时文件、缓存及本机原始分片。可从根目录核对。

```bash
sha256sum --quiet -c 2026-12/14/template_only_native_ablation/ARTIFACTS.sha256
```

## 查阅结果

- [TASKS.csv](TASKS.csv) 是完整的计划。PER_TRAJECTORY_RESULTS.csv 一行一条轨迹，空值表示未定义或未到达。无前缀为自由终读，last_、restricted_、K0_ 为同坐标复核。E0 为候选及实原子与键型，assignment 为候选到 option 索引的映射。
- SUMMARY.csv 的主表筛选 split=MAIN、stratum=multi、endpoint=free。row=arm 为组内结果，row=paired 为左组减右组。endpoint=restricted 对应共同 E0 受限终读。single 单列，seed、N、mono、low_rank、seen、full_joint_reference、E0_status 均只分层多片段。
- CONDITION_TRACE.jsonl 按 id、seed、arm 和 k 查阅。运动结束前异常以 aborted 结尾，保存失败的选图。REFRESH_EFFECTS.csv 区分原图、同坐标刷新和运动一步。MECHANISM.json 给出首次条件分叉、真实键长、动态换端点分组和独输原因。HISTORY_COMPARISON.csv 覆盖旧固定与动态两组的所有开发及主面板配对。
- [examples/index.json](examples/index.json) 列出主面板中按数值 id、seed 升序，三组都有终态坐标的首次模板独赢、独输及均失败。可本地打开各子目录 view.html 查看六帧。trajectory.json 另含受限终读。terminal.sdf 保留原始坐标、实原子与选图，不含作为条件的辅助节点。SDF 坐标按格式四位小数，JSON 保存原始精度。

