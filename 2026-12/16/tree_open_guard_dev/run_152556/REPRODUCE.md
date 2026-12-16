# 复算与归档说明

在 sigmadesign_v5 根目录操作。R 为 experiments/2026-12/16/tree_open_guard_dev/run_152556。使用本地 sigmadock 环境、相邻的 sigmadesign_v4 及冻结资产。不要在封存结果目录重新跑整套实验。复算请在同一父目录新建副本并使 R 指向副本。

## 本轮入口

新目录只复制本次 code、start.sh、execute.sh、ASSETS.json、GEOMETRY_GUARDS.json、CONFIG_FROZEN.yaml 和 INPUT_MANIFEST.csv，创建 checks、prior、tmp、structures、logs、shards、samples 目录。按如下顺序执行。

```bash
set -eu
bash "$R/start.sh" freeze
bash "$R/start.sh" seal FROZEN
bash "$R/start.sh" units
bash "$R/start.sh" seal SAMPLER_LOCK
bash "$R/execute.sh"
bash "$R/start.sh" evaluate
```

- freeze 核对开发输入及权重指纹，按 run_234134 登记的 SHA256 从 run_214725/prior 逐字节复制 384 个开发初态和 6 个工程初态。除指定的已发布封闭分量类别与大小统计外，未使用任何留出样本。units 仅作 CPU 校验，不向正式模型传入参考边。状态文件为 PROGRESS.json。
- 只允许 CPU 验收通过后启动 GPU，执行入口检查 CPU 结果与代码摘要。使用已配置的单张 A100，按 UUID 隔离，进程内为 cuda:0。工程回归在独立进程执行，随后运行四个常驻进程。每批最多四图，沿用节点边预算和 OOM 折半。若发生中断，检查 logs/session.log 和 STOP.json。没有硬异常时可用同一 execute.sh 按完整批次恢复。STOP 不得绕过。
- 本次未训练、未调整阈值、未附加引导或坐标修补。旧脚本 CONFIG_FROZEN.yaml 中还保留了历史其他网格字段。实际执行仅采用 PROTOCOL.json 的两条 OLD18 日程。运动期边分数下限 −4.59511985，终读严格 T1 ≥ 0。旧归档中的 T2 不参与比较。
- 只做离线复评分时，在包含原分片的副本上运行最后一行即可，不需要 GPU。复算仅在推理结束后加载蛋白逆坐标变换。SDF 使用 RDKit 标准 Kekulé 写法，按原顺序核验坐标、元素、电荷、氢计数、芳香性与化学键。没有可导出结果的轨迹保留状态，不伪造 SDF。
- 文件完整性在运行目录执行 `sha256sum -c DELIVERABLES.sha256` 与 `sha256sum -c SAMPLES.sha256` 检查。重新执行时 PID、时钟和压缩文件头可能不同。

补充验证在 evaluate 完成后运行 `bash "$R/start.sh" recheck`。它以整片森林代替解码时的两侧分量子问题，展开所有拒绝记录的外桥检查，并独立复算全量配对区间。checks/no_veto_numerics.csv 是对照无直接拦截轨迹与原始步骤摘要的额外诊断。新生成的样本使用 samples，原有对照沿用归档文件，见 PROTOCOL.json 的 archives 字段。
