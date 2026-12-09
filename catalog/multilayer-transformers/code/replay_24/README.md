# 2026-12-08 保存模型的独立复评

对七行查询数据表逐行核对历史报告的 SHA-256，并将其保存的目标和已按恢复顺序组装的模型送入原包的 `validation/validate_results.py`。`records/summary.csv` 每行给出一个模型的结果。`records/M*.json` 中的 `full_network.per_input` 包含该模型全部 24 个输入的逐项误差。

每个案例都以 NumPy `default_rng(20261208)` 重新初始化。按序列长度 1、2、3、5、8、11 和尺度 0.17、0.6、1.7、6.0 的嵌套顺序各取一个独立标准高斯矩阵，形状为模型宽度乘序列长度，再乘对应尺度。同宽模型共享完全相同的输入矩阵。评估器以 binary64 运行，BLAS 限用 1 线程，详见 `records/summary.json` 的软件版本和源码校验值。

输出通过条件为所有 24 项中最大的相对 Frobenius 误差不超过 0.001。7/7 通过，最大的一项来自六层 M11，为 8.89321443e-7。七例的归层也均经事后匹配确认。每例 JSON 另外给出 FFN gate、down-up 外积、Attention OV 和旋转 QK 的不变量误差。本次通过计数仅按整网输出；对于论文中单独的参数验收或 1200 输入表，可查阅当时的档案。本次复评没有执行恢复，也没有产生新的恢复查询数或恢复耗时。

## 复评方法

按下列固定版本复核时可使用 Python 3.12。本次环境为 Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、threadpoolctl 3.6.0。准备包含原包 `validation/` 的代码目录、含 `runs/` 的实验根目录，以及随附的七行查询数据 CSV。按实际解压位置替换三个路径，`--output` 指向新目录。

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 threadpoolctl==3.6.0
python -B replay.py \
  --toolkit /path/to/original_toolkit \
  --results-root /path/to/experiment_root \
  --cases /path/to/Transformer_Seven_Experiments_Normalized_Queries_20261127.csv \
  --output ./replay_result
```

当 `validation/` 和 `runs/` 位于同一个根目录时可省略 `--results-root`。历史报告只读，输出中的 `case_directory` 记为相对于实验根目录的路径。不同系统的 BLAS 或软件版本可能影响误差末位和评估用时。
