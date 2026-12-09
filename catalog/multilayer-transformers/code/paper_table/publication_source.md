# 论文统计口径

Xiaoen Lin, Ruijie Ma, Yi Chen, Hongbo Yu, Anyu Wang, Xiaoyun Wang, *Cryptanalytic Extraction of Multilayer Transformers*, IACR Cryptology ePrint Archive 2026/3082. 2026 年 11 月 27 日收件，11 月 29 日获批。原始机构条目与可检索的 11 月 29 日 PDF 镜像均指向 38 页版本。[IACR 条目](https://eprint.iacr.org/2026/3082) · [11 月 29 日 PDF 镜像](https://opencryptology.org/2026/3082/versions/20261129T205857Z.pdf)

CSV 抄录自第 31 页第 8.2 节表 5，与项目留存的 v51 提交稿逐行交叉核对。表中两个误差均向上舍入。时间保留论文的三位小数，单位为秒。查询数统计恢复时对网络的逐输入求值，排除验证。各例 q_scale=6、q_cubic=8。第 8.1 节记录硬件 AMD Ryzen 5 5600H、前向与数值差分 binary128、插值及矩阵分解 binary64。

每组 1,220 个验证序列，其中 1,200 个由独立 binary64 前向在导出的 binary64 参数上检验。序列长度最多 11，输入尺度范围 0.17 到 6。输出指标对所有验证序列、token 和残差坐标取绝对误差最大值，比较时使用对齐前的恢复模型。参数指标为逐层等价对齐后各投影元素的最大绝对误差。
