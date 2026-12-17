# SigmaDesign v5 冻结配方复核

实验于 2026 年 12 月 16 日启动，跨午夜完成。所有新增文件都位于本目录，所有路径相对此目录。封箱只用于本轮审核，历史主线与晋级结论均保持原状。

## 阅读顺序

1. 打开 [中文讲稿](presentation/LAB_MEETING_SUMMARY_ZH.md) 或 [组会幻灯片](presentation/SigmaDesign_v5_ZH.pptx)。[展示包](presentation.zip) 包括原分辨率图、配对附表、六组结构和 PyMOL 脚本。案例选自成功转化，用于解释现象。
2. [总表](SUMMARY.csv)、[配对](PAIRED.csv)、[分子级通过](PASS_AT_3.csv) 和 [实测耗时](PERFORMANCE.csv) 用 dataset 区分官方与留出。开发集另存于 [dev_summary.csv](checks/dev_summary.csv)，只读历史复算。官方 scope=all 仅含多片段。双未见是父体未见的子集。各层存在重叠，不能跨层求和。
3. [轨迹](PER_TRAJECTORY_RESULTS.csv) 的唯一键为 dataset、id、seed、arm。selected 追溯实际读出的轨迹。按 sdf_name 索引 official/structures 或 holdout/structures 下同方案的 SDF。坐标为原始蛋白坐标系，单位 Å。原子列表 contacts 和 folds 从 0 起算，案例脚本从 1 起算。没有后缀时不伪造结构。SPARSE_SUFFIX.csv 只列真实独立执行的后缀，最终 TRIG 已按采用规则合成。
4. [区域](REGION.csv)、[失败互斥账本](FAILURES.csv)、[可重叠事件](EVENTS.csv) 与 [非键碰撞](HOP_RESIDUALS.csv) 分别回答不同问题。raw_ 开头的项描述原始输出，缺坐标处记零，解读前先看 complete。面板主表用 eligible 门控。region 的 common 先检查两边都有坐标。非键碰撞按连通轨迹和所有有坐标轨迹各报一组。原子间无图路径的接触单列为 unlinked。
5. [复核记录](checks/final.json) 汇总封存前检查。原始启动设备记录、逐例支持度、逐步数值信息、SDF 回读和二次统计均在两个面板的 checks/ 中。全量案例如需重建，可利用 INPUT_MANIFEST.csv 中的复合物 ID 与历史数据索引定位口袋。

## 可验证性

进入本目录运行下列命令即可离线检查所有封存交付文件。临时目录 tmp/ 包括编译缓存和制图预览，不计入交付物。

```bash
sha256sum --check --quiet DELIVERABLES.sha256
```

这次采用历史实验环境及归档路径。推理依赖原始 C0 和 SigmaDock EMA 权重、历史帧与先验、只读的 v4 joint 和 SigmaDock 包及历史评价模块。这里不提供权重分发，也不构成全新服务器独立安装验证。start.sh 将补丁副本置于导入路径首位，CPU 复核隐藏所有 GPU。物理 GPU 0 和 UUID 在各面板启动前通过白名单核验。SAMPLER_LOCK.json 锁定抽样与解码依赖，FROZEN.json 锁定协议和输入。不要在此封存目录重跑会覆写结果的脚本。

- code/seal.py、rebuild.py、coverage.py、exact.py、freeze_review.py 分别核验历史、重建缓存、检查候选、枚举特殊树、冻结输入。仅 patch/sigmadesign5/templates.py 使用补丁，旧缓存不动。
- code/runner.py 使用已冻结的配置，执行首遍、无条件精修和稀疏后缀。官方另有零排斥组。每批同步 GPU，实测时间取各面板 logs/performance.jsonl，历史估算从原归档单列保留。
- code/rescore.py 从归档样本和新样本重打分、导出并回读 SDF。closure.py 和 check_bridge.py 在 CPU 上复核末态可桥接性，不改变解码过程。早期 CPU 复核日志保留在 logs/ 中，单片段空选边的检查和历史成环图的诊断经修正后重跑，通过结果见 validation.json 和 crosscheck.json。
- code/summarize.py 汇总各层和置信区间，check_tables.py 按父体显式重采样复算，extra_checks.py 复核区域区间、事件、采用和计时。sparse_diagnostics.py 比较稀疏与密集后缀在相同端点、起始坐标和逐步噪声下的差异。code/dev.py 汇总开发归档。report.py、figures.py、deck.py、cases.py 负责展示，finalize.py 检查后打包并输出校验和。
- PyMOL 需在空白会话中进入目标案例目录，运行 `@view.pml`。脚本会重置当前视图与对象。幻灯片经文件回读、尺寸和图片嵌入检查，未在 PowerPoint 中渲染。PyMOL 会话未实机渲染。距离标签 d_new 默认关闭，可用 `enable d_new` 观察。六个口袋和参考配体来自本地基准数据，分享前需核对数据许可。
