# 从历史记录核对 ePrint 2026/3082 表 5

在本目录执行 `python3 verify_table5.py`（Python 3.9+，仅标准库）。出现 `OK: 7 published rows agree` 表示论文七行与归档记录一致。用表格软件打开 `table5_crosscheck.csv` 可查看每行的运行 ID、目标种子、架构、查询、耗时、两类误差、最差投影和原报告行号。重新生成该 CSV 的命令为 `python3 verify_table5.py --write`。两个命令都可以离线执行，核对过程不会运行恢复或验证模型。

## 如何读一行

以六层行 M11 为例。种子 1，结构为 6 层、宽 20、每层 2 个 10 维头、每层 FFN 宽 40，局部维度 `k=15`。

| 数据 | 历史值 | 论文值及口径 |
|---|---:|---|
| 案例耗时 | 1510.812 秒 | 1510.812 秒，含默认验证，额外 1,200 条验证和事后参数对齐另行运行 |
| 原始网络前向次数 | 4,994,342 | 扣除 20 次默认验证，得到 4,994,322 |
| 输出最大绝对误差 | 2.391985 × 10⁻⁵ | 2.392 × 10⁻⁵ |
| 对齐后七类投影的逐元素最大绝对误差 | 2.163630 × 10⁻⁴，来自 Q | 2.164 × 10⁻⁴ |

`output_abs_max_1220` 覆盖对齐前恢复模型的默认 20 条与扩展 1,200 条输入，对所有 token 和坐标取最大绝对误差。扩展验证用独立 binary64 前向和导出的 binary64 权重。报告中另列的 24 条输入用于对齐后检查。参数列先作函数等价对齐，再取 Q、K、V、O、gate、up、down 七类投影的逐元素最大值。脚本用十进制运算，从报告显示精度向上保留四位有效数字，复算两列论文误差。

## 数据来源

| 文件 | 来源及用途 |
|---|---|
| `table5_published.csv`、`publication_source.md` | 公开稿第 31 页第 8.2 节表 5 的转录和出处。 |
| `author_records/experiments.tex` | `Transformer_Recovery_v51_LaTeX.zip` 中 `Transformer_Recovery_v51/experiments.tex`，含七行正文表、单位、误差定义和查询口径。 |
| `author_records/experiment_results_20261125/` | 同一 LaTeX 包中同名原目录的完整副本。`source_report.md` 为作者当时导入的报告，`extract_report.py` 为原有提取程序，`per_run_results.csv` 和 `results.json` 为其产物。核对程序校验原目录自附的 SHA-256 清单。 |
| `author_records/internal_notes/v49_r5_single_instance_20261127/` | 同一 LaTeX 包中同路径的 `SELECTION_RECORD.md` 、`selected_results.csv` 和 `selection.json`。作者记录了逐架构选例条件和七个运行 ID。 |
| `author_records/four_thread_report_20261126.md` | 项目中的《Transformer恢复实验结果汇总_4线程_接口实测_20261126(1).md》，保留字节，仅改名。脚本分别核对其历史表与此前导入稿。`md_line_*` 均指本文件行号。后文另附接口计数复测。 |
| `author_records/normalized_queries_20261127.csv` | 项目中的 `Transformer_Seven_Experiments_Normalized_Queries_20261127.csv` 原件的副本。`source_report_path` 和 `indexed_sha256` 取自此索引，对应原始 `report.json`。本目录的核对程序使用索引中的恢复查询数，并保留索引给出的路径与哈希。 |

七个运行 ID 依论文顺序为 M01、M04、M13、M07、M14、M15、M11。作者按原报告顺序，从每种架构具备完整运行成本、1,220 条输入误差和对齐参数误差的成功记录中取首个。六层 seed 0 的 M10 有中断续跑。同为六层 seed 1 的 R11 是另一次带局部计时的测量，耗时 1565.078 秒，缺扩展 1,200 条输入的结果。七行均取对应历史运行，不能据此估计新随机目标或首次尝试的成功率。

原历史提取器 `extract_report.py` 会写出并覆盖同目录的派生文件。如需复走原始制表步骤，可先复制 `author_records/experiment_results_20261125/` 至临时目录，在副本执行 `python3 extract_report.py`。新增的 `verify_table5.py` 默认仅读取归档和对照表。
