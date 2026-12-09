# 表 5 七个冻结目标的单例配置

每个 JSON 均取自该历史运行所属批次的 `resolved_config.json`，仅把 `architectures` 和 `seeds` 收窄为选中的一例。采样节点、差分步长、求解设置、探针种子、验证配置、各阶段时限、查询与内存限额均沿用相应批次的实值。历史运行的原生后端记录了 4 线程，原版命令行以 `--threads 4` 指定。

在解压包根目录执行以下命令可生成表 5 的六层目标。换成 M01、M04、M13、M07、M14、M15 的文件名和输出目录即可生成相应目标。

```bash
python3 toolkit/toolkit.py generate --config table5_configs/M11.json --threads 4 --output ./my_runs/M11
```

同一配置可传给 `toolkit.py run` 来执行恢复。本次在七个全新的临时目录分别执行了 `generate`。原版 CLI 保存的生效配置逐项等于对应单例配置，重新生成的目标配置哈希与归档报告一致。按原格式读出新旧两份 `target.npz` 的所有命名数组并计算 SHA-256，七例均与各自原报告的 `weights_sha256` 一致。此次验证限于目标生成。

`targets_verified.csv` 列出七个权重哈希及其历史运行来源。配置文件名相对于本目录，历史路径相对于原工具包根目录。生成后可在输出目录的 `targets/<结构>/seed_<种子>/<目标配置摘要>/target_metadata.json` 查到 `weights_sha256`。这个摘要覆盖按名称排序的数组、形状和小端 float64 数据，包括公共 RoPE 数组。
