# SigmaDesign v5 最终冻结配方复核 · run_232038

[中文汇报](presentation/LAB_MEETING_SUMMARY_ZH.md) · [组会 PPT](presentation/SigmaDesign_v5_ZH.pptx) · [展示包](presentation.zip) · [四张高清图](presentation/figures/) · [六对 PyMOL 案例](presentation/CASES_ZH.md) · [公开归档 ZIP](RESULTS.zip)

冻结 C0 与 SigmaDock EMA，零训练。M2 干净模板配合 OLD18_TREE_OPEN，最后使用 T15_ORIGNOISE 和 W1。终版采用真实独立稀疏后缀，使用无标签自检。以下为冻结结果，未改变主目录源码和历史归档。

|面板|physical|success|Pass@3|实测总耗时|
|---|---|---|---|---|
|官方多片段|170/219|161/219|62/73|286.20 秒|
|官方双未见子集|30/51|26/51|11/17|随官方面板计时|
|配方留出|579/768|502/768|216/256|1,211.54 秒|

官方此前已开封。双未见相对历史 OPEN_TRIG 的完整通过数持平。留出面板未用于 OPEN、M2 或 W1 选档，全部 256 个父体均命中过早期 C0 训练。留出密集筛选与稀疏执行的 success 逐条一致，physical 相差一条。各自的原始结果均保留。

- [逐轨迹结果](PER_TRAJECTORY_RESULTS.csv) · [总表](SUMMARY.csv) · [配对区间](PAIRED.csv) · [速度](PERFORMANCE.csv) · [区域指标](REGION.csv) · [碰撞分解](HOP_RESIDUALS.csv)
- [官方 SDF](official/structures/) · [留出 SDF](holdout/structures/) · [稀疏执行差异](holdout/checks/batch_diagnostics.csv) · [原始复核记录](checks/final.json)
- [实验代码](code/) · [审阅补丁](patch/templates_fix.patch) · [上一轮模板审计](../../template_mirror_bugfix/run_205327/README.md)

## 公开范围与核验

沿用仓库的日期目录，服务器上的 experiments/ 前缀省略。公开版包含统计表、复核代码、全部预测 SDF、展示材料和逐文件哈希。原始数据、模型及模板张量、先验、逐步样本和缓存保留在服务器。案例包只带前后预测及原始数据校验和，支持用自有文件恢复口袋和参考配体。主机路径已脱敏。原始封箱文件清单见 [ORIGINAL_DELIVERABLES.sha256](ORIGINAL_DELIVERABLES.sha256)，发布差异见 [PUBLICATION.json](PUBLICATION.json)。

[原始运行说明](README_ZH.md)、原始冻结哈希与 checks/final.json 的展示包哈希对应服务器版本。公开版不能直接替代原始运行环境重新推理。克隆后在本目录运行以下命令核验公开文件和压缩包。单独下载 RESULTS.zip 解压后只需第一条。

```bash
sha256sum --check --quiet DELIVERABLES.sha256
sha256sum --check --quiet RESULTS.sha256
```

以下命令在临时目录中从逐轨迹结果复核聚类区间、配对计数、接触类型和触发决策。需要 Python、NumPy 和 pandas，版本见 checks/final.json。

```bash
set -eu
out=$(mktemp -d)
cp -r official holdout "$out/"
ROOT="$out" OUT="$out" BASE=. PREV=. HIST="$PWD" MIRROR=. OPENBLAS_NUM_THREADS=1 python3 -B code/check_tables.py
```
