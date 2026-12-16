> 以下为原服务器执行记录。GitHub 按惯例省略 experiments/ 前缀，已移除本机路径和设备、进程标识。推理需要原始资产和本机配置，包括 SIGMADOCK_CHECKPOINT。原始冻结哈希仅追溯服务器版本。发布版请使用 ARTIFACTS.sha256 和 verify_public.py 复核。

# 运行与核验

本次结果根目录为 experiments/2026-12/16/tree_dp_template_refresh/run_234134。服务器按北京时间从 12 月 15 日晚运行至 12 月 16 日。工作区未能解析 Git HEAD，使用代码哈希与归档提交 89857e539233bf1757e59718d13008a6b4157924bca33e54cff9bc25bf833eee 追溯。需要原服务器上的项目、相邻的 SigmaDock、run_132319 的开发及工程输入，以及 run_214725 已保存的初态与历史分片。整个流程不读取留出集。

## 在独立目录重做

从服务器项目根目录执行。先确认物理 0 号卡空闲且 UUID 与本机记录一致。冻结脚本和原生加载器均核验外部资产。实际执行时先完成 CPU 两关，再执行单卡工程检查，最后执行正式推理。使用相同顺序可复现。

```bash
set -eu
S=experiments/2026-12/16/tree_dp_template_refresh/run_234134
H=experiments/2026-12/15/fixed_graph_redenoise/run_214725
R="$(dirname "$S")/run_$(date +%H%M%S)"
mkdir "$R"
mkdir -p "$R"/{checks,logs,offline,shards,samples,structures,tmp}
cp -r "$S/code" "$S/start.sh" "$R/"
cp "$H"/{CONFIG_FROZEN.yaml,GEOMETRY_GUARDS.json,ASSETS.json,INPUT_MANIFEST.csv} "$R/"
bash "$R/start.sh" freeze
bash "$R/start.sh" zero verify
bash "$R/start.sh" zero offline
bash "$R/start.sh" postzero
bash "$R/start.sh" gpu runner engineering
bash "$R/start.sh" gpu runner run
bash "$R/start.sh" results
bash "$R/start.sh" angles_extra
bash "$R/start.sh" extra_checks
```

工程检查与 run 之间必须等前一命令退出。本轮 GPU 两次调用在同一台机器上用 tmux 先后运行。进程异常退出且没有 STOP.json 时，断点续跑命令为 `bash "$R/start.sh" gpu runner run`。原始批次如未写全则整批按原种子重算。硬错误保留 STOP.json 与 incidents 中的现场，需先定位并修复。

## 代码与结果

- freeze.py 固定父体、模型、片段库、数据哈希、时间表、选择和触发规则。FROZEN.json 固定 CPU 和共用代码，SAMPLER_LOCK.json 在 CPU 门控后叠加正式采样与汇总代码。checks/engineering.json 绑定已验收版本。
- tree_dp.py 在树上做精确方向匹配，tree_decode.py 负责容量、无环约束与贪心边序。树形端点集合是贪心选择的，精确最优只针对已给定的端点和模板分数。T2 和 T1 共享几何与网络输出，T2 放宽到原 join floor。T2 没有读取真实边数，也没有独立位姿更新。
- zero.py 核对历史、穷举、重判。postzero.py 计算离线配对区间及方向分类。angles_extra.py 对端基极角和绕轴方位差做补充描述。仅对可用终态进行离线诊断，相关分母不混入正式主比较。
- pathway.py 沿用原始几何守卫和运动接口，runpath.py 接入无环选择、固定端点与逐次重分配。runner.py 负责持久进程、OOM 重试、工程检查与阶段门控。初态均为从历史文件只读加载且复核 SHA256 的原始张量。脚本中的 PREV 指 run_132319，HIST 指 run_214725。运动时主输入仅为隔离片段、口袋、当前刚体位姿、时间和既往预测。参考组只用离散端点与单键。工程参考组从指定的六条训练标签中仅提取编号。离线导出使用蛋白来源的逆坐标变换。
- results.py 按原始分母导出、复评和配对。SUMMARY.csv 的 all 表示整批 384 条，lock_eligible 是 EDM25_TREE 的 T1 连通可构图子集。N7+ 下 REF_EDM25 复用第一阶段的 REF25_REFRESH_T，无额外前向。T2 的运动耗时共用 T1。历史组的新增运行耗时为零。MECHANISM.csv 的失败项允许重叠，缺失终态另计。PAIRED.csv 的 gain 和 loss 对应左臂独赢、独输，pp 和区间的单位是百分点。通过先计算每个父体的配对总差再整体有放回重采样，条件子集只计该父体可用的配对。主比较不使用条件子集。
- structures/ 中每个实际输出保留原始核心坐标，SDF 是蛋白原坐标系，所有表中的 atom、edge、fragment、option 和 port 都从 0 编号，record 从 1 编号。SMILES.csv 和 GRAPHS.jsonl.gz 对未生成分子也保留任务占位与状态。REF25_ORIG 和 LOCK25_ORIG 仅为历史参照。T2 在同一终态有独立结构导出，但不得累加为额外独立采样。
- 运行中 `PROGRESS.json` 只报告当前分批进度，阶段记录见 DECISIONS.md 及 logs/performance.jsonl。所有时间均为墙钟秒。使用 `sha256sum -c ARTIFACTS.sha256` 核对结果。

## 附加复核与归档

extra_checks.py 仅在导出后运行。检查新旧分组、T1 与 T2 端点包含关系、锁定端点和 k=23 / 24 读出、逐步哈希、原始警戒值与磁盘 SDF 最大单原子欧氏误差。checks/secondary_pairs.csv 提供机制分析的父体聚类区间。checks/secondary_counts.csv 的 active_templates_changed 和 total_replacements 包含终态重选，纯运动期统计请用 checks/motion_checks.csv。same_endpoint_ref 以新参考组容量可行且原编号完全相同为条件，不作对称映射。

所有分析脚本均在本目录。新目录复现时这些脚本会一起被哈希，原运行的 FROZEN 与 SAMPLER_LOCK 分阶段生成，因此集合和带时间的元数据哈希可能不同。历史配置 CONFIG_FROZEN.yaml 仅作继承配置，实际解码与时间表按 PROTOCOL.json 执行。抓取本机版本时无法解析 Git HEAD，不能将历史归档标识作为当前工作树 HEAD。

RESULTS_234134.zip 包括分析所需的表格、脚本、校验记录、日志和结构。每步轨迹与张量留在服务器本运行目录的 samples/，不打包模型、缓存及输入资产。SAMPLES.sha256 用于在服务器核对原始轨迹。REFRESH_MAP.csv 标注每个采样步对应的时刻、噪声和条件读出。计算完成后撰写的中文报告和决策文字不由复现命令自动生成。
