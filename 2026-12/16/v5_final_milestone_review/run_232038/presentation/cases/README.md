# PyMOL 案例的本地恢复

公开版保留预测结构和观察原子对。已持有相应基准文件时，可在本目录使用 Python 3 运行以下命令。参数指向 index.csv 中 ligand 和 protein 相对路径的共同根目录。程序会先核对原始文件的 SHA256。脚本只为本地展示补齐文件。

```bash
python3 restore.py /path/to/dataset
```

进入案例目录，在空白 PyMOL 会话中执行 `@view.pml`。脚本会清空会话中的现有对象。案例说明见 [CASES_ZH.md](../CASES_ZH.md)。
