# 固定端点与模板更新消融

[中文报告](REPORT_ZH.md) · [统计汇总](SUMMARY.csv) · [轨迹结果](PER_TRAJECTORY_RESULTS.csv) · [实现](IMPLEMENTATION.md) · [示例](examples/) · [复现](REPRODUCE.md)

多片段共同自由终读下，固定组、模板组、动态组分别通过 75、76、72 条，每组计划 180 条。模板更新改变了运动，整体组装收益证据不足。

## 发布说明

本目录为结果归档。原始服务器路径、设备 UUID 已用占位符替换。ARTIFACTS.sha256 校验发布文件，SERVER_ARTIFACTS.sha256 和运行锁保留服务器原始哈希。逐轨迹 CSV 仅对异常堆栈中的路径脱敏。数值、分母、配置和示例未改动。

完整重放需在原服务器使用未脱敏的入口、基线、运行锁及外部资产。GitHub 归档不含模型权重、原始分片和大体积缓存。发布版入口中的 ARTIFACT_ROOT 指向服务器模型资产父目录。
