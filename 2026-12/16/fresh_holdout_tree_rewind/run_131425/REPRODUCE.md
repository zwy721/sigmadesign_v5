> GitHub 发布说明　以下命令记录服务器上的原始执行过程，适用于保留原锁、数据和本机资产的私有副本。公开包请用 `sha256sum -c ARTIFACTS.sha256` 校验。详情见 [README](README.md)。

# 一次性开封和离线复核

本目录位于仓库根目录下的 experiments/2026-12/16/fresh_holdout_tree_rewind/run_131425。运行依赖本机 Anaconda sigmadock 环境、同级 sigmadesign_v4、原生 EMA、冻结库及本机历史样本库。采样器读取隔离后的实原子片段键和口袋。蛋白坐标逆变换只在导出时使用。无训练步骤。

## 校验归档

从仓库根目录运行。测试锁的 SHA256 同时保存在 OPENED.json 和 DECISIONS.md。复核时建议将本目录完整复制到同层新目录，以下 R 指向副本，避免改变归档。不要在原目录再次启动生成。

```bash
R=experiments/2026-12/16/fresh_holdout_tree_rewind/run_131425
python -B - "$R" <<'PY'
from pathlib import Path
import sys, json, hashlib
r=Path(sys.argv[1])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'TEST_LOCK.json')==json.loads((r/'OPENED.json').read_text())['test_lock']
for p,h in json.loads((r/'TEST_LOCK.json').read_text())['files'].items():assert sha(r/p)==h,p
print('LOCK OK')
PY
```

## 当次执行顺序

开封前的命令如下，仅供审计。split 只读历史分组和数据源，按固定 SHA256 顺序在 8、9 桶取满 256。先选父体，再标训练暴露。freeze 写协议、版本、资产与清单哈希，在已锁目录拒绝执行。执行脚本先核实 GPU 映射，在独立进程完成工程门控，随后按固定顺序运行三波推理。

```bash
bash "$R/start.sh" split
bash "$R/start.sh" freeze
bash "$R/execute.sh"
```

推理进度见 PROGRESS.json 和 logs/session.log。意外中断且没有 STOP.json 时，用同一执行命令核对锁后从完整批次边界接续。整批已结算则跳过，部分落盘的批次拒绝自动重跑。发现硬异常后保留 STOP.json 与现场，不允许改参重开。已完成推理不再执行。只允许归档中的一个开封事件。

## 独立 CPU 复核

以下操作只在复核副本上执行，不需要 GPU。位姿和结果分片位于 samples，先验位于 prior。检查脚本验证输入摘要、逐步时间、外生流、刚体哈希链和固定边，调用冻结质量检查，写表、导出原坐标系 SDF 并从磁盘回读。TRIG 来自同一次 UNCOND 结果的确定性部署模拟。checks/independent_history.py 为单独的元数据交叉核验，不参与模型推理。

```bash
bash "$R/start.sh" evaluate
python -B "$R/checks/independent_history.py"
```

表中 raw_ 前缀表示未应用断连失败置零的原始检查项。PAIRED 的 left 为比较左臂，right 为右臂，pp 为左减右的百分点，lo95 和 hi95 来自父体聚类抽样。C0_miss 为空时不计算差值。相同种子按父体整簇配对。
## 最终导出与补充核验

evaluate 先生成与历史规范相同的芳香形式。为保证芳香氢与键级可完整回读，在副本中接着执行下列命令。首条仅按已有图与保存的世界坐标重新序列化，原始导出副本保存在 tmp。第二条用独立代码重算聚类区间、核对逐条选择与清洗结果，并将 SMILES 表中以主指标断连掩码误标的记录按原始化学状态标识。原始质量和冻结脚本不变。

```bash
bash "$R/start.sh" ../checks/export_sdf
$HOME/anaconda3/envs/sigmadock/bin/python -B "$R/checks/verify_export.py"
```

归档校验在本目录执行 sha256sum -c DELIVERABLES.sha256 和 sha256sum -c SAMPLES.sha256。前者覆盖报告、代码、表、检查与结构，后者覆盖输入、逆变换、先验及结果分片。副本复算后时间日志与压缩容器头可能变化。
