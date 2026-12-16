# 双通道刚体排斥实验复核

在服务器 sigmadesign_v5 根目录操作。依赖现有 sigmadock 环境、同级 sigmadesign_v4 的 SigmaDock 源码、既有只读模型与开发归档。运行前用 `nvidia-smi -i 0` 核对物理卡和占用。物理 0 须对应 `GPU-97064dc3-a6e1-49aa-a982-c64211930d9f`。脚本检查 UUID、只向 GPU 子进程暴露 0，映射成 cuda:0。所有 CPU 复查隐藏 GPU。

## 已完成归档的只读校验

```bash
R=experiments/2026-12/16/dual_force_repulsion_probe/run_174455
(cd "$R" && sha256sum --quiet -c DELIVERABLES.sha256 && sha256sum --quiet -c SAMPLES.sha256)
```

## 从头重放

在同一上级路径创建另一个全新 run，保留深度。不要将新结果写回本归档。以下命令要求物理 0 已获准并空闲。GPU 预检文件包含实时时间，故新运行协议以外的环境文件可有不同哈希。

```bash
set -eu
R=experiments/2026-12/16/dual_force_repulsion_probe/run_174455
Q="$(dirname "$R")/run_$(date +%H%M%S)"
mkdir "$Q"
mkdir "$Q"/{checks,logs,shards,samples}
cp -r "$R"/{code,start.sh,execute.sh,CONFIG_FROZEN.yaml,INPUT_MANIFEST.csv,GEOMETRY_GUARDS.json} "$Q/"
nvidia-smi -i 0 | tee "$Q/checks/gpu0.txt"
nvidia-smi -i 0 --query-gpu=index,name,uuid,memory.used,memory.total,mig.mode.current --format=csv | tee -a "$Q/checks/gpu0.txt"
bash "$Q/start.sh" freeze
bash "$Q/start.sh" seal
bash "$Q/start.sh" check cpu
bash "$Q/start.sh" verify_topology
bash "$Q/start.sh" gpu check gpu
bash "$Q/start.sh" lock
bash "$Q/execute.sh"
bash "$Q/start.sh" analyze
bash "$Q/start.sh" contacts
bash "$Q/start.sh" instrumentation
bash "$Q/start.sh" residual_check
bash "$Q/start.sh" suffix_clashes
bash "$Q/start.sh" final_check
bash "$Q/start.sh" paired_markdown
```

仅在尚未完成、无 STOP.json、无原任务运行、同卡同环境的工作副本中续跑

```bash
bash "$Q/execute.sh" && bash "$Q/start.sh" analyze && bash "$Q/start.sh" contacts && bash "$Q/start.sh" instrumentation && bash "$Q/start.sh" residual_check && bash "$Q/start.sh" suffix_clashes && bash "$Q/start.sh" final_check && bash "$Q/start.sh" paired_markdown
```

执行前 `start.sh` 固定解释器、原生依赖路径、环境缓存与线程设置。若缓存不存在，启动器复制历史原生 SO(3) 数值缓存。输入只取协议列明的开发 ID、种子与先验。R 参考端点单独取 run_214725 的开发参考端点文件。P 只取给定片段、口袋和模型预测。`INPUT_MANIFEST.csv` 按旧档逐字节保留，实际 ID 严格限于 PROTOCOL.json 的 first32 与 next96。

`code/freeze.py` 核验上游来源并复制 384 份先验。`code/check.py` 做基线复评、原生伪力定标和符号硬断言。`code/verify_topology.py` 用独立最短路与重合反例核对排除。`code/lock.py` 锁定采样器、配置和标定。封存时分阶段开发了纯 CPU 的附加审计脚本，重放时 seal 会一并锁定这些文件。`code/runner.py` 顺序执行每批次组别，先 first32，自动选档并冻结结果，再 next96。每组 4 个常驻进程，每批至多 4 图，按输入规模排序。若出现 STOP.json，保留现场并先定位。

`code/analyze.py` 从样本 JSON/PT 回读做 CPU 复评、摘要、父体配对区间和计时。`code/contacts.py` 独立基于原子对与边号复核增减、固定模板反事实与残余接触拓扑。两者均不需要额外前向。实际运行日志见 logs/ 与 DECISIONS.md。单条轨迹详见 `samples/<实际采样臂>/<id>_<seed>.json`，有终态的样本另有 .pt。归档对照在原只读路径解析。
