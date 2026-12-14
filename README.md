# SigmaDesign v5

[12 月 14 日原生条件反馈验证](2026-12/14/native_condition_joint_retest/REPORT_ZH.md) · [复核数据与配对轨迹](2026-12/14/native_condition_joint_retest/README.md)

已知片段、真实采样先验下，固定预测组装成功 75/180，动态刷新 71/180。动态减固定为 −2.22 个百分点，按父分子聚类的 95% 区间为 −10.73 至 +5.82。

给定蛋白口袋、片段身份和片段刚体位姿，模型为跨片段位点对打分，并在合法的两端虚拟点模板中预测连接方式。当前归档实验固定片段数量和加噪位姿，使用 NoBond / Single 候选。

[连接解码器](sigmadesign5/net/connection_decoder.py) · [冻结编码器](sigmadesign5/net/model.py) · [过夜实验报告](2026-12/13/connection_autonomous_overnight/REPORT_ZH.md) · [训练路线对照](2026-12/13/connection_training_route/README.md) · [模板梯度对照](report.md)

## 从输入到整图

|阶段|实现|关注点|
|---|---|---|
|输入与候选|[connection_data.py](sigmadesign5/connection_data.py)、[templates.py](sigmadesign5/templates.py)、[connection_input.py](sigmadesign5/connection_input.py)|片段位点、联合模板、位姿和冻结节点标量|
|编码|[net/model.py](sigmadesign5/net/model.py) 中的 EquiformerV2、[FrozenEncoder](sigmadesign5/connection_input.py)|冻结 SigmaDock EMA 权重，读取节点标量|
|连接和模板预测|[ConnectionDecoder](sigmadesign5/net/connection_decoder.py)|256 维、3 层、8 头，位点自注意力和口袋交叉注意力，两个方向的分数取平均|
|监督与训练|[soft_labels.py](sigmadesign5/soft_labels.py)、[objective.py](sigmadesign5/objective.py)、[train_connection.py](sigmadesign5/train_connection.py)、[formal.py](sigmadesign5/formal.py)|连接分类、模板监督、训练及恢复|
|选择与评价|[基础贪心](sigmadesign5/decoding.py)、[原 D](2026-12/13/connection_training_route/code/evaluation/logit_d.py)、[D+](2026-12/13/connection_autonomous_overnight/scripts/search_plus.py)、[完整图评价](sigmadesign5/evaluation.py)|原 D 支持回看模板，D+ 还允许替换已选连接|

仓库根目录保存通用模型代码。日期目录保存实验专用实现和审阅材料。通用网络保留 DOUBLE 输出通道，本轮掩码禁用该通道。过夜长测采用[共同起点与原 D](2026-12/13/connection_autonomous_overnight/FINAL_SELECTION.json)。通用 CLI 的贪心预测与实验 D 的行为有区别。训练分支、学习率及筛选条件见[实验配置](2026-12/13/connection_autonomous_overnight/CONFIG.json)和[决策规则](2026-12/13/connection_autonomous_overnight/DECISION_RULES.json)。

## 核对代码版本

在仓库根目录运行。只需 Python 3.11 或更高版本。脚本逐项比对 16 个 Python 模块与实验前记录的 [SOURCE.json](2026-12/13/connection_autonomous_overnight/SOURCE.json) 中的 SHA-256。

```bash
python3 -B tools/verify_model.py
```

## 环境和测试

实测环境为 Python 3.12.13、PyTorch 2.11.0+cu128、torch-geometric 2.8.0、e3nn 0.6.0、RDKit 2026.3.3。原项目使用相邻的 SigmaDesign v4 工程提供 `sigmadesign.joint`、片段库读取器与 `upstream/SigmaDock/src`。该工程及其中的 [SigmaDock](https://github.com/alvaroprat97/sigmadock) 需要另行准备。参考版本为 v4 记录的 SigmaDock 提交 `64c7e84608a46eb6bcd82353465c72bf4f919e2d`。v5 中基于 SigmaDock 的网络保留[上游许可](sigmadesign5/net/LICENSE-SigmaDock)。

在已安装 v4 原生运行环境的机器上，激活该 Python 环境并设置路径。下面的单元测试使用轻量测试输入，无需 GPU、训练权重或原始数据集。

```bash
export SIGMADESIGN_V4="${SIGMADESIGN_V4:-$PWD/../sigmadesign_v4}"
export SIGMADESIGN_PYTHON="$(command -v python)"
export PYTHONPATH="$PWD:$SIGMADESIGN_V4/upstream/SigmaDock/src:$SIGMADESIGN_V4${PYTHONPATH:+:$PYTHONPATH}"
bin/sigmadesign-v5 --help
CUDA_VISIBLE_DEVICES= "$SIGMADESIGN_PYTHON" -B -m unittest discover -s tests -v
```

训练和推理还依赖本地资源。通过 `SIGMADOCK_CHECKPOINT` 与 `SIGMADOCK_CACHE` 指定上游权重与 SO(3) 缓存，通过 `SIGMADESIGN_LIBRARY` 指定 r7.2-port-repaired 片段库。正式数据预处理使用 `CROSSDOCKED_ROOT` 与 `CROSSDOCKED_SPLIT`。模型权重、优化器、冻结特征、数据库和原始 CrossDocked 文件未随源码发布。

## 可选的真实输入复核

若本地保留了完整的 v5 实验目录，在上一节的环境下将 `V5_EXPERIMENT_ROOT` 指向原工程根目录，目录下应有 `experiments/2026-12`。脚本读取已封存的节点特征、口袋、候选布局及本地检查点，只重算连接和模板两个输出头及其共享网络。它不运行训练或重新评估全体复合物。

```bash
CUDA_VISIBLE_DEVICES= "$SIGMADESIGN_PYTHON" -B tools/verify_model.py --experiment-root "${V5_EXPERIMENT_ROOT:?请指定原 v5 实验目录}"
```

实测通过 17 项单元测试。对开发集复合物 80939 的两次低噪声输入，CPU 复核各覆盖 30 个候选位点对、11,829 个模板分数。相对封存的 GPU 输出，两个种子的连接和模板 logit 最大绝对误差均小于 0.00005。复核使用绝对容差 0.0001。
