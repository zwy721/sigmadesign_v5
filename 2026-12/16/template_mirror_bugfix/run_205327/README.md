# SigmaDesign v5 模板翻折修复实验 · run_205327

128 个开发父体、3 个固定种子，共 384 对。全程冻结 C0 和 SigmaDock，未使用官方 100 复合物测试集。M2 从源头重建模板库，在 W1 触发精修下完整通过 282/384，比原版 W1 增加 19 条，成功率差为 +4.95 个百分点，父体聚类 95% 区间为 [1.04, 9.11]。与 M1 相比净增 5 条，区间包含零。

- [中文结论与限制](REPORT_ZH.md) · [静态审计](AUDIT_ZH.md) · [分层配对分析](PAIRED_ZH.md)
- [审阅补丁](templates_fix.patch) · [实验代码](code/) · [硬测试结果](checks/unit_tests.json) · [回放验证](checks/verification.json)
- [逐轨迹结果](PER_TRAJECTORY_RESULTS.csv) · [碰撞拆解](HOP_RESIDUALS.csv) · [选边变化](EDGE_CHANGES.csv) · [全部发布文件压缩包](RESULTS.zip)

补丁仅供审阅，未合入主源码。全部 541 条参考边及 128 个联合模式仍可表示。M2 有 6 个参考端点的标签距离变差，全库 94 个片段主体的化学组合减少。历史 63 条轨迹中有 4 条不满足预设的任一分类，已在审计中单列。

## 验证发布内容

在本目录中运行以下命令。

```bash
sha256sum -c DELIVERABLES.sha256
sha256sum -c RESULTS.sha256
```

RESULTS.zip 解压后包含相同的发布文件及 DELIVERABLES.sha256。无需模型、GPU 或原服务器即可复核配对统计。下列命令需要 Python 3.12 和 NumPy 2.4.4，在临时目录中重算并逐字节核对主要表格。

```bash
set -eu
out=$(mktemp -d)
mkdir -p "$out/checks"
cp PROTOCOL.json "$out/"
cp checks/*_replayed.json "$out/checks/"
OUT="$out" BASE=. PREV=. HIST="$PWD/2026-12/16/tree_dp_template_refresh/run_234134" OPENBLAS_NUM_THREADS=1 python3 -B code/statistics_run.py
for name in SUMMARY PAIRED INTERACTIONS HOP_RESIDUALS PERFORMANCE CLASH_TRANSITIONS EDGE_CHANGES METRICS_CI PER_TRAJECTORY_RESULTS; do
  cmp "$name.csv" "$out/$name.csv"
done
```

## 发布范围

沿用此前实验归档惯例，GitHub 路径省略服务器的 experiments/ 前缀。原始运行目录保持不变。发布副本已将主机绝对路径替换为占位符，启动脚本通过环境变量读取权重位置。变更前后的文件哈希见 PUBLICATION.json。原始运行的 PROTOCOL、ASSETS 和启动脚本哈希仍由原冻结记录引用，发布副本不可直接替代原始文件做冻结回放。

ORIGINAL_DELIVERABLES.sha256、SAMPLES.sha256、FROZEN.json 和 SAMPLER_LOCK.json 供原服务器归档核验。GitHub 未包含权重、模板张量、逐步轨迹、先验、缓存及原始开发数据。重跑完整推理还需要原实验环境和历史依赖。正式训练与推理代码均未在本提交中改动。
