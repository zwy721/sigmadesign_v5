# 官方 C0 双未见一次性复核

所有命令从 sigmadesign_v5 工作区根目录运行。本机没有可读的 Git 元数据，实际依赖版本和 SHA256 由 ENVIRONMENT、ASSETS、TEST_LOCK、FROZEN 记录。外部依赖包括相邻的 sigmadesign_v4 与 r7.2-port-repaired 发布目录。保留原始结构与推理分片，不重新生成封存样本。

## 只读验证

```bash
R=experiments/2026-12/16/c0_unseen_official_promotion/run_160847
python3 -B - "$R" <<'PY'
from pathlib import Path
import json,hashlib,sys
r=Path(sys.argv[1])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'TEST_LOCK.json')==json.loads((r/'OPENED.json').read_text())['test_lock']
for k,v in json.loads((r/'TEST_LOCK.json').read_text())['files'].items():
    assert sha(r/k)==v,k
print('LOCK OK')
PY
/home/zhouwanyao/anaconda3/envs/sigmadock/bin/python -B "$R/checks/verify_archive.py"
```

## 实际执行顺序

下列是归档命令，只用于了解构建过程。禁止在已封存目录重新建清单、开封或调参。重建 CPU 审计需在空副本中准备同路径布局、原始库、官方文件、日志与初始归档配置。代码目录中 audit.py 按 canonical SMILES 区分父体，去手性 Murcko 骨架的空值全部作为同一类，跨复合物重复的规范父体共用一个簇。

```bash
bash "$R/start.sh" extras
bash "$R/start.sh" audit
bash "$R/start.sh" support
bash "$R/start.sh" freeze
bash "$R/execute.sh"
bash "$R/start.sh" evaluate
```

execute.sh 先运行工程回归，再由四个常驻进程执行同一张 A100 上的五个推理批次序列。正式多片段先行、单片段另行。首次打开记录于 OPENED.json。只有外部中断且锁哈希不变、无 STOP.json、分片批次完整时，原 execute.sh 可接续未完成批次。硬异常禁止自动续跑。已完成时请使用上面的只读核验命令。

evaluate.py 在 CPU 复评分并产生结构、图、指标和门槛判定，写入同名结果文件。若需重复复评分，只能在独立副本执行，并保留 code、inputs、frames、prior、samples、logs、checks 及根目录锁文件和配置。相对位置应与归档相同。TRIG 不启动第二次推理，使用和 UNCOND 相同的后缀结果，按锁定规则计算选择与耗时估算。

`test_manifest.csv` 是全部 100 例，`INPUT_MANIFEST.csv` 为 77 例及 6 个训练回归输入。所有 official 输入张量仅含片段 key、蛋白图及元素，frames 仅用于结构导出。输入映射规则见 code/audit.py。外部条目仅做可表示性清查，不能归入官方测试。

## 补充审计和报告

开封前最初工程脚本的局部变量冲突及现场已保存在 checks/preopen_attempt_1。正式的 TEST_LOCK 与该版本相比，FROZEN 中只有 code/runner.py 哈希变化。以 OPENED.json 的哈希为准。下列脚本仅执行结果核算和展示，不参与模型调用、方案选择或锁定分组。只在归档的独立副本运行写入型检查。

```bash
/home/zhouwanyao/anaconda3/envs/sigmadock/bin/python -B "$R/checks/verify_exposure.py" > "$R/checks/independent_exposure.json"
python3 -B "$R/checks/region_accounting.py"
python3 -B "$R/checks/render_details.py"
```

工作区根目录执行 `(cd "$R" && sha256sum -c ARCHIVE.sha256 --quiet)` 可检查最终工件。缓存、临时中间文件和清单自身不在最终摘要中。
