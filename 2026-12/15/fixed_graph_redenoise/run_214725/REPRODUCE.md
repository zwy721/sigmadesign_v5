> 此页记录原服务器执行方式。GitHub 目录按历史惯例省略 experiments/ 前缀。公开副本已移除机器路径、设备和进程标识，未附模型、训练输入或中间缓存。原始锁文件记录服务器字节。请用本目录的 ARTIFACTS.sha256 校验公开文件，用 python3 verify_public.py 离线核对主表及结构。官方源码版本及地址见 [详细报告](DETAILS_ZH.md)。

# 复现与检查

在服务器的 sigmadesign_v5 根目录运行。使用原 sigmadock Conda 环境、相邻 sigmadesign_v4 的 SigmaDock、项目内的历史原生适配器及 run_132319 的输入快照。不要在原结果目录重做完整试验。下列命令创建独立副本，物理 0 号卡 UUID 由 start.sh 校验，只映射到 cuda:0。需要对应的执行权限和空闲显存。

```bash
S=experiments/2026-12/15/fixed_graph_redenoise/run_214725
R="$(dirname "$S")/repeat_$(date +%Y%m%d_%H%M%S)"
mkdir "$R" &&
cp -r "$S/code" "$S/official" "$S/start.sh" "$S/reference.sh" "$R/" &&
cp experiments/2026-12/15/connection_correction_next/run_132319/{ASSETS.json,GEOMETRY_GUARDS.json,CONFIG_FROZEN.yaml} "$R/" &&
bash "$R/start.sh" freeze &&
bash "$R/start.sh" engineering &&
bash "$R/start.sh" run &&
bash "$R/start.sh" export
```

进程意外中断且无数值事故时，在同一目录使用下列命令。运行中不会并发启动第二个 GPU 作业。按原始批次恢复，保留先验、样本次序和种子。对已有 STOP.json 的现场先定位异常，禁止跳过故障继续统计。

```bash
bash "$R/start.sh" resume && bash "$R/start.sh" export
```

若满足 DECISIONS.md 中的参考端点诊断条件，主统计之后另运行下列命令。第二个命令在参考诊断中也可断点续跑。最终一次 export 汇总主对照并单列参考组。

```bash
bash "$R/start.sh" endpoints &&
bash "$R/reference.sh" &&
bash "$R/start.sh" export
```

## 入口及文件含义

- `code/freeze.py` 从固定源码提取时间表，核对 CUDA、清单、权重记录与输入哈希。PROTOCOL.json 是两套运行时间表的依据，CONFIG_FROZEN.yaml 里的 refresh_steps 对应旧配方，edm_refresh 对应新配方。实际运动记录保存在 samples/组名/ID_seed.json。FROZEN.json 固定配置，checks/engineering.json 绑定通过回归的代码。
- `code/pathway.py` 复用 run_132319 的运动记录、几何守卫和临时选图，调用原 native、core、move、assess。每条轨迹的 prior 由 ID、REAL_START、seed、k、stream 派生；原生平移乘以 2.7 转为 Å。只在构图和力矩计算中换算原点。没有额外平移限制、吸引力、重嵌入或 MMFF。
- `code/runner.py` 管理 4 个进程、最多 4 个图的批次，沿用节点、边预算。单批中任意硬异常留存现场，普通质量失败继续。旧流程与官方配方的权重、片段和口袋、动态选择器、终态 decoder_D 相同，完整扩散参数与终点有变化。官方配置的独立整分子预处理、打分、重排均未套用到给定片段实验。
- `code/report.py` 只读终态做 CPU 复评分和导出。analyze 只检查数值，适合首批收齐后查看。export 生成完整表格和分子。SDF 在蛋白原坐标系中，末态坐标从口袋坐标做逆变换，未向配体对齐。结构记录号从 1 开始。CONNECTIONS.csv 和 GRAPHS.jsonl.gz 的实原子、片段、边、端口、选项编号从 0 开始。分子文件保留可导出的失败结构，SMILES.csv 还列出缺失终态的任务及原因。
- PER_TRAJECTORY_RESULTS.csv 的 steps、heads、connector_nfe 对应当前一遍实际运动、连接头和实原子特征编码次数。total_ 前缀包含所需第一遍。packed 计数由每个批次首条记账，仅在组内求和。pack_share_s 是工作进程批次耗时的分摊，墙钟用 PERFORMANCE.csv 的 wave_wall_s 和 total_wall_s。③④ 分别加回同一次 ②，合计实耗时只加一次。多次中断时应另据任务日志计入未完成分片的耗时。
- SUMMARY.csv 按全流程、首批、N、种子和 ② 的共同连通可构图候选分层。own_buildable_connected 只作各组自有末态的补充描述。PAIRED.csv 按父体重抽 10,000 次，随机种子 81271。共同候选切片按父体重抽该父体所有符合条件的种子，并按路径计权。全量父体每人 3 个种子。区间为百分位区间，pp 为百分点。last_ 取最后运动图。same_c_ 对同一个 ② 端点及模板、不同末态坐标重评，仅用作区分几何与图解释。
- 参考诊断仅提取冻结标签中的原子编号与键型。指定参考边后，复用 ② 末态的 C0 双向模板分数和相对边次序，整体平移参考边 logit 使其全部可选，屏蔽其余边。若 decoder_D 未返回全体参考边则失败。无测试参考构象、模板标签或重合对齐输入。此诊断只能检验当前表征下的局限，不能当成生成成绩。

## 独立核对和封包

在四组和所需诊断都已导出后，可执行以下检查。核对历史只读两个开发分片。checks/reference_lock.json 固定参考诊断入口和只有端点与键型的清单。此前首次运行诊断触发过参考边容量断言，参考组须使用上述 reference.sh 入口。

```bash
export OUT="$(realpath "$R")"
export PREV="$(realpath experiments/2026-12/15/connection_correction_next/run_132319)"
export BASE="$(realpath 2026-12/14/native_condition_joint_retest)"
P="$HOME/anaconda3/envs/sigmadock/bin/python"
"$P" -B "$OUT/code/check_old.py"
"$P" -B "$OUT/code/verify_out.py"
"$P" -B "$OUT/code/diagnostics.py"
```

MECHANISM.csv 在可重跑及参考可表示的交集上列出失败原因，类别可以重叠。TRANSITIONS.csv 逐个配对记录得失。checks/verification.json 与 checks/WARNINGS.csv 可定位少量早期位移、半径告警。数据包不包含权重、网络缓存或故障现场的张量。全量坐标、图与状态见 structures/，原始逐步分片、张量及现场留在服务器的运行目录。
