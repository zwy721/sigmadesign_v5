# SigmaDesign v5 双通道刚体排斥实验 · run_174455

在 128 个开发父体、每个父体 3 个配对种子上，预测树仅在末段精修施加温和排斥（W1），自检触发口径的完整组装通过数由 253/384 增至 263/384。配对净增 2.60 个百分点，按父体整簇抽样的 95% 区间为 [1.04, 4.43]。本轮使用给定片段、冻结权重，未开启官方测试集。

- [中文主报告](REPORT_ZH.md)和[分层配对表](PAIRED_ZH.md)
- [方法及限制](DETAILS_ZH.md)、[复核说明](REPRODUCE.md)和[采样代码](code/)
- [汇总](SUMMARY.csv)、[配对差](PAIRED.csv)、[逐轨迹明细](PER_TRAJECTORY_RESULTS.csv)和[时间](PERFORMANCE.csv)
- [碰撞转化](CLASH_TRANSITIONS.csv)、[接触事件](CONTACT_EVENTS.csv)、[残余碰撞](HOP_RESIDUALS.csv)和[坐标贡献](MECHANISM.csv)
- [核验记录](checks/)和[完整结果包](RESULTS.zip)

## 归档说明

GitHub 省略服务器工作区的 `experiments/` 路径前缀。复现实验需要服务器上的模型、开发数据和历史归档。参考树结果只用于机理诊断。

在此目录运行以下两条命令即可验证已发布文件和压缩包。

```bash
sha256sum -c DELIVERABLES.sha256
sha256sum -c RESULTS.sha256
```

`SAMPLES.sha256` 供服务器核验先验、逐步记录及张量。GitHub 保留其哈希清单，未上传模型、缓存、先验及逐步张量。首次离线汇总遇到脚本同名导入错误，保留了原始日志；修正后的复评见 [rescore.log](logs/rescore.log) 和 [aggregation.json](checks/aggregation.json)。
