# Transformer 参数恢复工具包

版本：20261121.1。此包整理了按论文第 2–6 章实现的恢复流程，以及本次数值稳定性改进。它能生成不同规模的随机 Transformer，执行 FFN、Attention、组件排序和输出验证，并保存参数、配置、诊断和断点。它是可运行的研究实验代码，不保证任意合法网络都可恢复。

**先运行默认的两层网络。原六层网络配置已提供，但之前的三个六层实验均中断，尚不能声称完整恢复成功。** 历史逐例结果见 `validation/known_results.md`；本次发布测试见 `validation/release_checks.json`。

## 1. 安装与最短运行方法

推荐 Python 3.12、Linux 或 Windows 的 WSL。主要依赖版本已固定在 `requirements.txt`。这不是含 Python 和依赖的离线安装包；安装依赖需要联网，安装后实验本身无需联网，也不下载模型。

Linux / WSL，在解压后的目录中执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python toolkit.py doctor
python toolkit.py run --output runs/quickstart --threads 4 --verify
```

默认是 **2 层、激活维度 12、每层 3 头、每头 4 维、FFN 宽度 16，参数种子 0、1、2 共三个网络**。`--verify` 在恢复后再用独立前向实现检查 24 个新输入。首次 `doctor` 会在本机编译高精度查询后端，需要 GCC `g++`、libquadmath 和 OpenMP；Debian/Ubuntu 一般可用 `sudo apt install build-essential` 安装编译工具。`doctor` 会报告实际编译错误，不会替你安装软件。

Windows 原生环境也提供无需编译器的 `mp80` 路径。在命令提示符 CMD 中：

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe toolkit.py doctor --precision mp80
.venv\Scripts\python.exe toolkit.py generate --output runs\generated
.venv\Scripts\python.exe toolkit.py run --precision mp80 --output runs\mp80 --verify
```

**Windows 原生完整恢复未经本次实机验证。** `mp80` 很慢，目前只验证过其高精度 FFN 三次观测与 native 后端一致；Attention 差分的精度路径也不同，不能视为已验证等价替代。要重现已验证的完整结果，推荐 WSL/Linux 的默认 `binary128_mixed`。仅生成网络和查看已有结果不需要 C++ 编译器。

完整命令帮助：`python toolkit.py --help`，或 `python toolkit.py run --help`。

## 2. 自己指定网络规模

原来要求的六层网络，每个规模测试三个参数种子：

```bash
python toolkit.py run --layers 6 --d-model 20 --heads 2 --d-head 10 --d-ff 40 --count 3 --seed-start 0 --output runs/main6 --threads 4 --verify
```

先保存配置、自己编辑，再运行也可以：

```bash
python toolkit.py config --layers 6 --d-model 20 --heads 2 --d-head 10 --d-ff 40 --save my_config.json
python toolkit.py run --config my_config.json --output runs/my_test --verify
```

| 参数 | 含义 | 要求 |
|---|---|---|
| `--layers` | Transformer 层数 | 至少 2 |
| `--d-model` | 激活维度 d | 等于 heads × d-head |
| `--heads` | 每层头数 | 正整数 |
| `--d-head` | 每个头的维度 r | 偶数，至少 2；当前 RoPE 用二维旋转块 |
| `--d-ff` | gate / up 扩张后的神经元数 | 大于 d-model |
| `--ffn-k auto` | FFN 恢复所用切向维数 | 默认自动选，通常不需设置 |
| `--count 3 --seed-start 0` | 每种规模生成多少参数样本 | 此例使用种子 0、1、2 |
| `--seeds 7 21 100` | 显式指定参数种子 | 不与 count / seed-start 混用 |

所有层使用相同宽度和头数。结构是 pre-RMSNorm、残差、causal softmax Attention、Q/K RoPE、SwiGLU；无偏置、embedding、词表投影或训练过程。输入是可直接控制的连续向量，输出是末端隐藏状态；当前归一化不含待恢复的可学习 gain。RMSNorm 的 epsilon 和 RoPE 常数公开。各头、各层和各矩阵分别采样，不共享随机权重。

维数预检检查当前恢复器的必要条件；通过仍须检验实际秩、拼接和输出误差。**合法网络不等于当前方法可恢复。** 例如单头网络可生成，但本实现 Attention 的打分恢复维数条件不成立，会被预检拦下，不会当作成功。`--try-inapplicable` 可显式运行诊断，不能绕过真实秩检查。

## 3. 参数里的数如何随机

默认使用 `numpy.random.Generator(numpy.random.PCG64(seed))`。从下表中的实数分布采样后保存为 **float64**；不是在全部 64 位浮点数位模式中均匀抽样。各参数的理论均值为零，但有限样本的均值不必精确为零。

| `--distribution` | `--scale s` 的意思 | Q/K/V/O/gate/up | down |
|---|---|---|---|
| `fan_in_normal`（默认） | 全局 gain，默认 1 | N(0, s²/d) | N(0, s²/d_ff) |
| `normal` | 标准差 | N(0, s²) | N(0, s²) |
| `uniform` | 区间半宽 | U[-s,s) | U[-s,s) |

默认 d=12、d_ff=16 时，Q/K/V/O/gate/up 的标准差约 0.288675，down 为 0.25。改变查询算术精度不会重新以高精度随机生成目标参数，目标始终是同一份 float64 权重。

```bash
# 与原实验相同的按宽度缩放的正态分布
python toolkit.py generate --distribution fan_in_normal --scale 1 --count 3 --output runs/fanin

# 所有矩阵元素标准差 0.2
python toolkit.py generate --distribution normal --scale 0.2 --count 3 --output runs/normal

# 所有矩阵元素在 [-0.3,0.3) 均匀采样
python toolkit.py generate --distribution uniform --scale 0.3 --count 3 --output runs/uniform

# 另外把 gate 的采样幅度乘 0.5，把 down 的幅度乘 2
python toolkit.py generate --parameter-multiplier gate=0.5 --parameter-multiplier down=2 --output runs/multipliers
```

把以上命令的 `generate` 改成 `run` 就会接着测试恢复。不同分布和幅度的生成已经测试，**并未声称所有这些分布都做过完整恢复验证**；尺度太大可能导致饱和、太小可能使观测信号不足。

同一版本、规模、生成配置和 seed 会产生相同权重。改变 seed 就换一个样本；恢复探针使用单独的 `probe_seeds`，不会借用真实权重。需要每次自动抽种子时加 `--random-seeds --count 3`；实际抽到的种子会写入 `resolved_config.json`，之后用该配置复现即可。

高级 JSON 配置中，`fan_in_normal` 的倍率字段是 `generation.gain`；历史遗留的 `generation.scale: 0.3` 对该分布不起作用。命令行 `--scale` 会正确映射到 gain。`normal` 和 `uniform` 使用 `generation.scale`；若直接编辑 JSON 从自定义 fan-in 配置切换分布，请把非 1 的 gain 删掉或改为 1（命令行切换会自动处理）。旧名称 `uniform_scale_normal` 仅兼容历史“统一标准差正态分布”，它不是均匀分布。

## 4. 连网络规模也随机选

```bash
python toolkit.py random-config --shape-count 4 --architecture-seed 20261121 --layers-options 2,3,4 --heads-options 2,3 --head-dims 4,6,8,10 --ffn-expansions 1.5,2,3 --count 3 --seed-start 0 --save random_networks.json
python toolkit.py generate --config random_networks.json --output runs/random
python toolkit.py run --config random_networks.json --output runs/random --threads 4 --verify
```

先枚举候选列表的笛卡尔积，令 d=heads×d_head、d_ff=ceil(expansion×d)，去重并筛掉不满足当前必要维数条件的规模，再以 `architecture-seed` **均匀无放回抽取 4 个不同规模**。每个规模再取 3 个参数 seed，共 12 个网络。规模种子和权重种子是两回事。配置旁的 `.sampling.json` 记录候选空间和抽样方法。

加 `--legal-only` 可保留结构合法但超出当前恢复器范围的规模，适合只生成或研究失败边界。随机规模可能明显增加运行时间和内存，建议先查看生成的 JSON，再启动恢复。

## 5. 看结果、验证和读出矩阵

```bash
python toolkit.py summary --output runs/quickstart
python toolkit.py verify --output runs/quickstart
# 直接复核包内六个历史成功案例，无需重新恢复
python toolkit.py verify --output reference_results
```

结果目录中的主要文件：

| 文件或目录 | 内容 |
|---|---|
| `resolved_config.json` | 本次解析后的完整配置，含实际种子 |
| `summary.csv` / `summary.json` | 本次调用的逐例结果、阶段状态、误差和查询数；CSV 可用 Excel 打开 |
| `summary_all.csv` / `.json` | 运行 summary 命令后的全部已保存案例汇总 |
| `targets/规模/seed_编号/配置哈希/target.npz` | 原始 float64 网络矩阵 |
| 同目录 `target_metadata.json` | 分布公式、标准差/上下界、种子、形状、哈希 |
| `cases/规模/seed_编号/精度/配置哈希/` | 每例完整报告、恢复组件和观测缓存 |
| `recovered_network.json` | 按恢复顺序组装的完整网络；只有完成相应阶段才有 |
| `independent_validation.json` | 独立前向结果及参数等价量误差 |
| `independent_validation_summary.json` | 独立验证的通过 / 失败 / 未完成汇总 |

`success` 表示完整主流程及其输出检验通过；`generated_only` 仅表示生成了参数；`selected_stages_completed` 仅表示指定阶段完成；`incomplete_*` 是中断或资源限制；`failed_observed_recovery_condition` 说明实际恢复条件/检查失败。没有完整网络的案例不会被独立验证记为通过。

默认主流程测 20 个保留输入，相对误差阈值为 1e-3，可用 `--heldout-count`、`--error-goal` 改。独立验证再用 24 个新输入，覆盖长度 1/2/3/5/8/11 和尺度 0.17/0.6/1.7/6，并检查层归属、保存组件与组装的一致性。具体误差比“成功”标签更有信息；这些有限测试不是对所有输入等价的证明。

读取目标矩阵：

```python
import numpy as np
weights = np.load("实际路径/target.npz", allow_pickle=False)
print(weights.files)
print(weights["layer_0_head_0_Q"])
```

目标矩阵的行列约定：Q/K/V 为 r×d，O 为 d×r，gate/up 为 d_ff×d，down 为 d×d_ff。层和头均从 0 编号。将恢复结果导出为同样的矩阵名称：

```bash
python export_parameters.py --network 实际路径/recovered_network.json --output recovered_parameters.npz
```

恢复只要求正确等价类，Q/K、V/O 可以相差允许的换基，FFN up/down 也可能互相抵消缩放，头和神经元可置换。不能直接要求每个矩阵逐元素等于原矩阵。独立验证比较 OV、带 RoPE 的 QᵀR^{-lag}K、FFN gate 及 down⊗up 等量，并比较完整输出；真值仅用于生成模拟黑盒及事后评价，恢复器只接收查询接口与公开结构。

## 6. 精度、数值方法和恢复范围

| 模式 | 实际含义 | 发布验证情况 |
|---|---|---|
| `binary128_mixed`（默认） | GCC `__float128`，113 位有效二进制精度；高精度原始查询、径向外推、FFN 三次观测和 Attention 差分；之后线性代数为 float64 | Linux 上完整测试；Windows 推荐 WSL |
| `mp80` | mpmath 80 位十进制精度用于原始查询、径向外推和 FFN 三次观测；Attention 目前在 G0 转 float64 后差分；线性代数仍是 float64 | 已测 FFN 观测一致性和断点；未验证整条流程与默认模式相当 |
| `float64` | 全双精度对照，使用四点三次估计 | 易受消减误差影响，不代表稳定版本表现 |

`float128` 不能笼统理解为 128 位有效精度；本包也不是整个恢复流程都采用 256 位算术。网络权重、观测计算和后续 SVD/特征分解的精度分别记录。

本版稳定性改进：用 QR 正交化的四次空间与 gate³×线性多项式空间求交，代替对平方算子求最小奇异向量；采用八点整数权重三次估计；用有重叠坐标块拼接平面；已知 down 方向后联合多输出测尺度；排序方程去掉可消去的项。真实零空间维数、秩和拼接检查仍保留，没有把目标参数补入恢复结果。有限外推步长、采样、阈值和自动 k 选择是论文描述之外必须明确的数值实现选择，均可在配置/源代码中检查。

## 7. 时间预算、续跑和资源

默认每阶段时间上限 14400 秒、原始查询预算 60000000、排序稠密工作区预算 2048 MiB。规模变大时费用增长很快。以下参数在启动前设置：

```bash
python toolkit.py run --config my_config.json --output runs/long --stage-timeout 28800 --query-budget 100000000 --max-memory-mib 4096 --threads 4
```

Ctrl+C 会保留已经落盘的结果和观测；用**相同命令及输出目录**重新运行，可继续未完成案例，并跳过已有终态结果。观测按 anchor 原子保存，尚未落盘的工作可能重做。修改配置（包括预算）通常会选中另一个案例哈希目录，不承诺自动跨配置迁移缓存。需要重新做一轮而保留旧结果时，加 `--fresh` 创建新子目录。

报告区分本次调用实际查询数和保存阶段的查询成本，不能把复用阶段的数字都算作新查询，也不能把不完整中断记录当精确累计成本。原生批处理被强制终止时，中断批次的实际成本可能只能给下界。时间/内存预算是检查点约束，不是操作系统硬限制；单个大型 SVD 可能在检查前超过预算。避免多个进程同时向同一个输出目录写入；不同实验可用不同 output 目录。

## 8. 包内内容与来源

- `toolkit.py`：统一命令入口；`export_parameters.py`：恢复矩阵导出。
- `src/`：随机网络、黑盒前向、高精度查询、FFN、Attention、排序及实验管理。
- `examples/quickstart.json`：默认两层三种子；`main_6layers.json`：原六层三种子；`original_12_cases.json`：原四种规模共 12 例。
- `validation/`：生成一致性、数值观测、续跑、独立验证和本次发布检查记录。
- `reference_results/`：12 个原始目标网络、6 个历史完成的恢复网络及报告。其他案例状态见 `known_results.md`，没有混作成功记录。

旧报告中的绝对路径是原实验元数据；当前独立验证按随包保存的目标文件和权重哈希定位，不依赖旧工作目录。高精度共享库在本机编译，ZIP 不包含预编译二进制、虚拟环境或观测大缓存。

依赖来源：[NumPy 2.3.5](https://pypi.org/project/numpy/2.3.5/)、[SciPy 1.17.0](https://pypi.org/project/scipy/1.17.0/)、[mpmath 1.3.0](https://pypi.org/project/mpmath/1.3.0/)、[threadpoolctl 3.6.0](https://pypi.org/project/threadpoolctl/3.6.0/)。安装采用上游包，不捆绑第三方安装器。
