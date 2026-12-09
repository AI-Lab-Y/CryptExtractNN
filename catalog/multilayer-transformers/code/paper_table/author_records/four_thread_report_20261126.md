# Transformer恢复实验结果汇总 4线程接口实测版

实测任务启动时间：2026-11-25 23:57:55，Asia/Shanghai。状态：**全部完成**。

本文件在原有实验数据之后追加了直接测量的查询接口次数。第1至9节保留历史4线程恢复结果及此前参数对齐分析，第10节为本轮独立复测。历史权重的参数对齐误差仍只对应历史恢复参数；本轮新权重没有重新做参数对齐。两轮结果通过同一原模型的参数哈希关联，不能将历史参数误差直接归给新权重。

本轮按原设置进行16次完整恢复：12个original模型、3个人工网络和一次单列的六层重复测量。均使用4个原生查询线程，不复用锚点观测或恢复阶段；R11保持其历史BLAS单线程，其余为4线程。原程序和所有原始参数保持只读，所有计数日志及本轮恢复参数写入独立目录。

统计日期：2026年11月25日。补充版保留上一版的4线程恢复记录，新增事后对齐、接口调用次数复核和历史累计记录。

original_12_cases.json 对应的4种结构、3个种子，共12个模型均有成功恢复记录。默认20个输入与另存的1,200个扩展输入中，原始恢复模型观察到的最大相对输出误差为 **3.437020e-06**。12个模型均已有事后参数对齐结果，Q和K的单独误差与联合打分矩阵误差见第5节。

另列出此前人工构造的3个网络，其恢复记录也均成功。本文采用已保存的4线程恢复记录，没有重新恢复模型。此次在独立目录新增4份对齐参数及误差计算，并以保存的原模型、恢复模型和对齐模型做本地前向一致性检查；未调用原黑盒查询接口。源程序、原模型和原有恢复参数均未修改。

**耗时限制**：6层seed 0的最终成功运行复用了此前全部56个局部锚点观测；其612.594秒及1,338,662次查询只表示最后一次续跑成本。补查历史记录后，两次调用的记录耗时合计为1,621.184秒，原始F查询计数合计为5,152,790。该合计包含中断前已记录的成本，不是一次不中断的从头测速；中断时在途批次仍有计数不确定性，详见第8.2节。

## 1 实验范围和统计口径

### 1.1 模型结构

下文L为Transformer层数，d为token隐藏维度，h为每层注意力头数，r为每头维度，m为FFN隐藏宽度；k为FFN恢复的局部坐标设置，不属于原模型的层宽。模型编号用于关联各张结果表。

| 模型编号 | 结构名 | L | d | h | r | m | k | 种子 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M01至M03 | L2_d12_h3_r4_ff16 | 2 | 12 | 3 | 4 | 16 | 8 | 0 / 1 / 2 |
| M04至M06 | L2_d16_h2_r8_ff24 | 2 | 16 | 2 | 8 | 24 | 9 | 0 / 1 / 2 |
| M07至M09 | L3_d12_h3_r4_ff16 | 3 | 12 | 3 | 4 | 16 | 9 | 0 / 1 / 2 |
| M10至M12 | L6_d20_h2_r10_ff40 | 6 | 20 | 2 | 10 | 40 | 15 | 0 / 1 / 2 |
| M13 | L3_d12_h2_r6_ff18 | 3 | 12 | 2 | 6 | 18 | 9 | 20261122 |
| M14 | L4_d16_h2_r8_ff24 | 4 | 16 | 2 | 8 | 24 | 11 | 20261122 |
| M15 | L5_d20_h2_r10_ff32 | 5 | 20 | 2 | 10 | 32 | 13 | 20261122 |

### 1.2 精度和线程

上述15个模型的report.json均记录precision为binary128_mixed，binary128_backend.threads为4。这是原始黑盒前向与相关差分使用IEEE binary128、后续插值和分解等使用float64的混合精度流程；不能理解为整个求解器均以128位精度运行。扩展输入报告采用独立float64前向，使用保存的float64模型系数，因此不同验证表的计算精度与输入集合也不同。

此前汇总不以12线程调优运行替代旧数据，不把微基准测速当作完整模型恢复时间。除六层seed 0明确标注的续跑外，其余主表记录的FFN局部观测均未复用缓存锚点。

### 1.3 输出误差

相对输出误差为单个输入序列上“恢复输出与原输出之差的Frobenius范数”除以“原输出的Frobenius范数”。表中最大值是在指定输入集合内取最大，不是对所有可能输入的误差上界。绝对输出误差是该集合中所有输出元素的最大绝对差。

默认验证为20个输入，序列长度取1、2、4、7，尺度取0.3、1、3。扩展验证每个模型为50个独立种子批次，每批24个输入，共1,200个输入；长度为1、2、3、5、8、11，尺度为0.17、0.6、1.7、6。扩展报告的已保存网络哈希与当前对应recovered_network.json一致。

本文的“默认与扩展最大值”只取这20+1,200个已保存观测值的最大值，不重新计算同一精度下的统一基准。事后对齐另有24个输入，单独列出，不与原始恢复模型的1,220个输入混算。

### 1.4 时间和查询数

运行时间直接采用report.elapsed_seconds，单位为秒，表示该次记录中的案例运行耗时。它不包括额外1,200个扩展输入验证和单独参数对齐的耗时；续跑记录也不包括此前各次中断的完整成本。

查询数采用raw_query_counts.binary128，按底层原始黑盒映射F的标量等价前向求值次数统计，已包含径向外推各节点及差分模板各节点，也包含默认heldout阶段的20次查询。一个批量接口调用可以对应多次这样的前向求值，因此该数值不能当作Python/C++接口被调用的次数。若只看本表记录中的恢复阶段查询成本，可从总数减去heldout的20次。完整成功运行的实际跨语言查询接口调用次数可由已保存计数与对应代码重建，第8.1节给出结果和推导。

程序中的raw_query_counts是所选阶段记录之和，不代表跨重试累计成本；raw_query_counts_this_invocation才是此前汇总实际新发起查询数。本表15条记录中两者相同，但M10未包括已缓存观测的历史查询成本。

## 2 original_12的恢复结果

下表12条记录的status均为success，默认验证均达到原报告预设的1e-3相对误差目标。表内时间和查询次数与对应原始成功记录保持一致。

| 编号 | 结构 | seed | 运行时间 秒 | 原始F查询数 | 默认20输入最大相对误差 |
| --- | --- | --- | --- | --- | --- |
| M01 | L2_d12_h3_r4_ff16 | 0 | 24.668 | 668,396 | 3.638299e-10 |
| M02 | L2_d12_h3_r4_ff16 | 1 | 24.896 | 668,396 | 3.004248e-12 |
| M03 | L2_d12_h3_r4_ff16 | 2 | 24.614 | 668,396 | 5.189575e-11 |
| M04 | L2_d16_h2_r8_ff24 | 0 | 72.913 | 1,311,572 | 2.998237e-09 |
| M05 | L2_d16_h2_r8_ff24 | 1 | 72.699 | 1,311,572 | 3.543149e-10 |
| M06 | L2_d16_h2_r8_ff24 | 2 | 72.762 | 1,311,572 | 1.239392e-08 |
| M07 | L3_d12_h3_r4_ff16 | 0 | 52.306 | 929,132 | 2.645639e-09 |
| M08 | L3_d12_h3_r4_ff16 | 1 | 51.895 | 929,132 | 6.350831e-10 |
| M09 | L3_d12_h3_r4_ff16 | 2 | 52.138 | 929,132 | 1.044673e-08 |
| M10 | L6_d20_h2_r10_ff40 | 0 | 612.594 续跑 | 1,338,662 | 3.045908e-08 |
| M11 | L6_d20_h2_r10_ff40 | 1 | 1510.812 | 4,994,342 | 5.226158e-07 |
| M12 | L6_d20_h2_r10_ff40 | 2 | 1516.888 | 4,994,342 | 3.437020e-06 |

**M10的解释**：FFN两个局部块分别复用28个锚点观测，新采集锚点均为0；缓存内容是三次系数和插值残差等观测，后续恢复计算仍重新进行。其恢复结果与误差可以和其他模型比较，但612.594秒不能用于判断六层seed 0从头恢复比seed 1或seed 2快多少，也不能将1,338,662当作其完整攻击查询总量。

## 3 original_12的扩展输入验证

下表各行的扩展输入数均为1,200。“原恢复绝对最大值”覆盖默认20个输入与扩展1,200个输入；“对齐24输入”来自另存的forward_validation.json，评价对象为对齐后的模型。

| 编号 | 扩展1200相对最大值 | 默认与扩展相对最大值 | 原恢复绝对最大值 | 对齐24输入相对最大值 |
| --- | --- | --- | --- | --- |
| M01 | 7.540714e-10 | 7.540714e-10 | 5.292580e-09 | 4.135001e-10 |
| M02 | 1.927981e-11 | 1.927981e-11 | 1.132683e-10 | 3.700225e-12 |
| M03 | 1.416153e-10 | 1.416153e-10 | 8.295760e-10 | 1.162567e-10 |
| M04 | 8.033964e-09 | 8.033964e-09 | 4.520480e-08 | 2.564703e-09 |
| M05 | 1.940325e-09 | 1.940325e-09 | 1.267113e-08 | 8.783865e-10 |
| M06 | 4.867488e-08 | 4.867488e-08 | 1.517215e-07 | 2.616952e-08 |
| M07 | 8.980881e-09 | 8.980881e-09 | 4.355936e-08 | 1.348380e-09 |
| M08 | 1.789056e-09 | 1.789056e-09 | 6.817570e-09 | 9.652888e-10 |
| M09 | 1.060796e-08 | 1.060796e-08 | 9.553474e-08 | 6.729564e-09 |
| M10 | 1.204095e-07 | 1.204095e-07 | 1.339481e-06 | 3.285697e-08 |
| M11 | 2.203785e-06 | 2.203785e-06 | 2.391985e-05 | 1.448711e-06 |
| M12 | 3.303829e-06 | 3.437020e-06 | 2.108116e-05 | 1.268383e-06 |

最大相对输出误差出现在M12默认验证，为3.437020e-06；最大绝对输出误差出现在M11，为2.391985e-05。相对和绝对误差的最差模型不必相同，因为各输入的原输出范数不同。

QK联合指标CSV中的Max_Output_Error来自另一个既存验证口径，不能直接作为1,200输入验证的最终最大误差。本文输出误差以运行报告和全部扩展批次的full_network字段为准。

## 4 original_12的参数对齐误差

### 4.1 对齐的含义

原参数只在恢复完成后的对照阶段用于选择合法排列和坐标自由度；并未被复制为恢复权重。每层内部重新排列注意力头和FFN单元，不改变层顺序。Q与K使用同一个受RoPE约束的坐标变换，V与O使用同一个可逆变换，FFN的up和down采用互逆缩放。目标没有可学习的RMSNorm增益，因此这里不需要额外恢复归一化增益。

对齐的逆变换为Q_align=C⁻¹ Q_hat，K_align=Cᵀ K_hat，V_align=S⁻¹ V_hat，O_align=O_hat S；up_align=up_hat/λ，down_align=λ down_hat。gate保持数值，只参与单元排列。C按RoPE旋转平面分块，由缩放与旋转构成，并与公开RoPE旋转矩阵R对易。

这些变换消除分解不唯一带来的坐标差异，不表示黑盒能唯一识别原始训练坐标。现有24输入对照中，全部12模型对齐前后的最大相对输出变化为1.561403e-15，关键不变量的最大变化为2.064955e-15。

### 4.2 全模型和最差参数误差

相对参数误差统一以原参数的Frobenius范数作分母。总体误差先将全部可学习参数展平，再计算一次相对范数；矩阵最大值在每个注意力头的Q/K/V/O及每层完整FFN权重矩阵之间取最大；组件最大值则将FFN细化至单个单元向量，避免局部误差被整层范数稀释。逐元素绝对最大值在所有可学习参数元素上取最大。公开常量R和rope_angles不计入可学习参数误差。

| 编号 | 总体相对误差 | 矩阵相对误差最大值 | 头或单元相对误差最大值 | 逐元素绝对误差最大值 |
| --- | --- | --- | --- | --- |
| M01 | 1.016994e-09 | 2.835339e-09 | 2.835339e-09 | 3.507803e-09 |
| M02 | 2.026192e-11 | 8.891697e-11 | 8.891697e-11 | 8.860601e-11 |
| M03 | 2.202934e-10 | 6.371713e-10 | 6.371713e-10 | 7.060057e-10 |
| M04 | 1.767342e-09 | 3.961694e-09 | 1.532947e-08 | 1.180009e-08 |
| M05 | 1.067284e-08 | 3.527493e-08 | 3.527493e-08 | 4.152515e-08 |
| M06 | 2.736630e-08 | 9.339072e-08 | 1.094663e-07 | 9.445112e-08 |
| M07 | 2.930012e-09 | 1.316677e-08 | 1.316677e-08 | 1.466082e-08 |
| M08 | 4.847776e-10 | 2.264248e-09 | 2.264248e-09 | 1.732780e-09 |
| M09 | 2.481246e-09 | 6.111649e-09 | 2.989590e-08 | 1.616520e-08 |
| M10 | 1.265604e-06 | 4.674315e-06 | 4.674315e-06 | 6.500636e-06 |
| M11 | 3.645944e-05 | 1.309316e-04 | 1.309316e-04 | 2.163630e-04 |
| M12 | 2.454703e-07 | 6.757621e-07 | 2.863181e-06 | 1.688416e-06 |

M11的最差组件为K，相对误差约1.309316e-04。因此“输出误差较小”不等于“每一项Q/K参数都已达到同等数量级的逐元素恢复精度”。第5节提供更直接反映Q/K共同作用的指标。

## 5 Q和K的分别误差及联合指标

### 5.1 联合指标定义

对每层每个注意力头，比较打分双线性矩阵B_ℓ=QᵀR⁻ℓK，其中ℓ取0至11，B_ℓ为d×d矩阵。对每个B_ℓ计算“恢复矩阵与原矩阵之差的Frobenius范数”除以“原矩阵Frobenius范数”，再在全部层、全部头和全部12个相对位置中取最大，得到下表的QK联合最大误差。方向符号遵循现有代码的R⁻ℓ约定。

Q和K分别为r×d矩阵，两者通过内积共同决定注意力分数。若Q_hat=CQ、K_hat=C⁻ᵀK且C与R对易，则Q_hatᵀR⁻ℓK_hat与QᵀR⁻ℓK相同。单独Q、K的数值差异可以较大，而注意力打分矩阵差异较小。联合指标因而适合补充评价这种分解，不应只用两个单独误差推断注意力是否恢复失败。

表中Q/K单独误差均为对齐后、所有层与头中的最大相对Frobenius误差。联合值沿用现有qk_joint_metrics.csv，且已与每个模型transforms.json中各头的maximum_score_original_relative_error最大值核对一致。无需新做Q/K拟合。

| 编号 | Q单独最大误差 | K单独最大误差 | QK联合最大误差 | 比较的打分矩阵数 |
| --- | --- | --- | --- | --- |
| M01 | 2.773367e-09 | 2.835339e-09 | 8.734899e-10 | 72 |
| M02 | 8.588842e-11 | 8.891697e-11 | 2.080763e-11 | 72 |
| M03 | 6.371713e-10 | 5.616139e-10 | 1.385804e-10 | 72 |
| M04 | 3.430855e-10 | 3.608772e-10 | 1.858796e-11 | 48 |
| M05 | 3.217159e-08 | 3.527493e-08 | 3.577784e-09 | 48 |
| M06 | 8.705548e-08 | 9.339072e-08 | 4.928895e-09 | 48 |
| M07 | 1.118344e-08 | 1.316677e-08 | 3.022170e-09 | 108 |
| M08 | 2.264248e-09 | 1.418860e-09 | 4.818182e-10 | 108 |
| M09 | 5.533946e-09 | 4.599832e-09 | 1.319617e-09 | 108 |
| M10 | 4.674315e-06 | 4.442148e-06 | 1.404321e-07 | 144 |
| M11 | 1.263534e-04 | 1.309316e-04 | 6.651319e-06 | 144 |
| M12 | 5.775203e-07 | 6.757621e-07 | 2.957221e-08 | 144 |

M11中Q和K的单独误差分别约1.263534e-04与1.309316e-04，联合打分矩阵误差约6.651319e-06，明显小于单独因子误差。该联合误差衡量注意力打分的参数作用，不直接等于完整网络输出误差；最终输出还受softmax、OV以及跨层组合影响。此前汇总联合比较只覆盖已记录的相对位置0至11。

## 6 original_12的其他参数分项误差

V和O按单个头取最大，gate、up、down按单个FFN单元向量取最大，均已完成合法排列和对应缩放对齐。因此这些FFN数值可能大于第4节中按整层矩阵计算的误差。

| 编号 | V | O | gate | up | down |
| --- | --- | --- | --- | --- | --- |
| M01 | 2.179322e-11 | 2.195933e-11 | 2.727472e-11 | 2.079262e-11 | 2.748297e-11 |
| M02 | 3.601423e-13 | 3.756510e-13 | 1.622472e-11 | 2.594453e-11 | 1.097838e-11 |
| M03 | 8.106794e-12 | 6.056569e-12 | 6.748648e-11 | 3.122096e-11 | 4.933993e-11 |
| M04 | 1.611352e-13 | 1.511746e-13 | 1.128632e-08 | 1.532947e-08 | 6.536725e-09 |
| M05 | 1.198834e-10 | 1.206190e-10 | 6.871323e-10 | 5.243897e-10 | 3.225085e-10 |
| M06 | 1.236548e-10 | 1.541577e-10 | 1.094663e-07 | 4.765402e-08 | 4.549788e-08 |
| M07 | 6.300001e-11 | 6.027863e-11 | 3.695551e-09 | 1.719292e-09 | 1.915808e-09 |
| M08 | 1.473723e-11 | 1.366637e-11 | 2.158534e-09 | 1.685719e-09 | 9.922103e-10 |
| M09 | 2.133258e-11 | 1.944296e-11 | 2.989590e-08 | 1.984741e-08 | 1.333049e-08 |
| M10 | 2.833556e-09 | 1.966319e-09 | 1.034904e-07 | 3.266637e-08 | 6.007040e-08 |
| M11 | 9.694213e-08 | 7.309825e-08 | 6.759956e-08 | 4.004102e-08 | 1.781530e-08 |
| M12 | 1.791286e-10 | 1.251731e-10 | 2.863181e-06 | 8.858298e-07 | 2.113816e-06 |

以下补充各参数族的逐元素最大绝对误差。其中Q与K也分别给出，避免将相对范数误差与逐元素误差混为一谈。

| 编号 | Q绝对最大值 | K绝对最大值 | V绝对最大值 | O绝对最大值 | gate绝对最大值 | up绝对最大值 | down绝对最大值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M01 | 3.188239e-09 | 3.507803e-09 | 1.627579e-11 | 1.323316e-11 | 1.534317e-11 | 1.001427e-11 | 8.251400e-12 |
| M02 | 7.420980e-11 | 8.860601e-11 | 2.809974e-13 | 2.689030e-13 | 8.955392e-12 | 1.726019e-11 | 5.426805e-12 |
| M03 | 7.060057e-10 | 4.604992e-10 | 5.874162e-12 | 5.106027e-12 | 6.214118e-11 | 1.878930e-11 | 3.461209e-11 |
| M04 | 3.110465e-10 | 4.100332e-10 | 1.213196e-13 | 1.497275e-13 | 4.450830e-09 | 1.180009e-08 | 2.734527e-09 |
| M05 | 2.714566e-08 | 4.152515e-08 | 1.119438e-10 | 1.055999e-10 | 4.494313e-10 | 2.993344e-10 | 2.179928e-10 |
| M06 | 9.445112e-08 | 8.415206e-08 | 8.096291e-11 | 1.067337e-10 | 7.873018e-08 | 2.852072e-08 | 1.626339e-08 |
| M07 | 9.068391e-09 | 1.466082e-08 | 6.046745e-11 | 3.691636e-11 | 3.145599e-09 | 8.596051e-10 | 1.087284e-09 |
| M08 | 1.732780e-09 | 1.611716e-09 | 1.229532e-11 | 1.396885e-11 | 9.486910e-10 | 1.001582e-09 | 5.235682e-10 |
| M09 | 5.823787e-09 | 4.291895e-09 | 2.036837e-11 | 1.309530e-11 | 1.489524e-08 | 1.616520e-08 | 4.004629e-09 |
| M10 | 6.500636e-06 | 6.427081e-06 | 6.051531e-09 | 2.050166e-09 | 5.606941e-08 | 2.901254e-08 | 2.180576e-08 |
| M11 | 2.163630e-04 | 1.689063e-04 | 1.651264e-07 | 6.205599e-08 | 1.858469e-08 | 2.439366e-08 | 5.119621e-09 |
| M12 | 5.771803e-07 | 9.277281e-07 | 3.538332e-10 | 1.047143e-10 | 1.688416e-06 | 5.304351e-07 | 5.226623e-07 |

## 7 其他成功模型

### 7.1 人工构造的三个网络

这三个模型不是k可行性扫描或失败复现案例，独立于original_12列出；种子均为20261122，均使用4线程，默认heldout和扩展输入记录均可用。

| 编号 | 结构 | 运行时间 秒 | 原始F查询数 | 默认20输入相对最大值 | 扩展1200相对最大值 |
| --- | --- | --- | --- | --- | --- |
| M13 | L3_d12_h2_r6_ff18 | 51.002 | 944,396 | 3.296506e-09 | 5.728942e-09 |
| M14 | L4_d16_h2_r8_ff24 | 188.887 | 1,645,022 | 2.767840e-09 | 2.376066e-09 |
| M15 | L5_d20_h2_r10_ff32 | 609.100 | 2,738,870 | 3.147835e-08 | 6.832220e-08 |

| 编号 | 默认与扩展相对最大值 | 默认与扩展绝对最大值 | 参数对齐后的分别误差 |
| --- | --- | --- | --- |
| M13 | 5.728942e-09 | 1.940945e-08 | 已补齐 见下表 |
| M14 | 2.767840e-09 | 1.457081e-08 | 已补齐 见下表 |
| M15 | 6.832220e-08 | 5.512353e-07 | 已补齐 见下表 |

现有扩展报告还保存了下列参数不变量，已经可以给出这三个模型的QK联合误差。OV为每个头的O与V乘积；down⊗up消去FFN两向量的互逆缩放。这些数值属于已有事后比较，并不构成一份新的参数对齐结果。

| 编号 | QK联合最大相对误差 | OV最大相对误差 | gate最大相对误差 | down⊗up最大相对误差 |
| --- | --- | --- | --- | --- |
| M13 | 3.076562e-10 | 3.013824e-12 | 5.472687e-09 | 6.190529e-09 |
| M14 | 8.977304e-10 | 2.770139e-11 | 5.259907e-09 | 3.685004e-09 |
| M15 | 8.414512e-09 | 2.580657e-10 | 1.862027e-07 | 1.139882e-07 |

QK联合指标同样比较全部层、全部头与相对位置0至11。此次已用保存的参数补齐三个网络的事后对齐，使用的排列、RoPE约束变换与up/down互逆缩放规则同第4节；未改变层顺序。

| 编号 | 总体参数相对误差 | 矩阵相对误差最大值 | 头或单元相对误差最大值 | 逐元素绝对误差最大值 |
| --- | --- | --- | --- | --- |
| M13 | 1.079485e-09 | 2.084019e-09 | 5.601838e-09 | 3.954585e-09 |
| M14 | 3.865711e-09 | 1.593934e-08 | 1.593934e-08 | 1.555717e-08 |
| M15 | 5.221128e-08 | 2.090355e-07 | 2.090355e-07 | 3.503105e-07 |

| 编号 | Q单独最大相对误差 | K单独最大相对误差 | QK联合最大相对误差 | 打分矩阵数 |
| --- | --- | --- | --- | --- |
| M13 | 1.831535e-09 | 1.897527e-09 | 3.076562e-10 | 72 |
| M14 | 1.463540e-08 | 1.593934e-08 | 8.977304e-10 | 96 |
| M15 | 1.444882e-07 | 2.090355e-07 | 8.414512e-09 | 120 |

| 编号 | V相对最大值 | O相对最大值 | gate相对最大值 | up相对最大值 | down相对最大值 |
| --- | --- | --- | --- | --- | --- |
| M13 | 3.302895e-12 | 2.149761e-12 | 5.472687e-09 | 5.282902e-09 | 5.601838e-09 |
| M14 | 2.290692e-11 | 1.760699e-11 | 5.259907e-09 | 2.307731e-09 | 3.618312e-09 |
| M15 | 1.717913e-10 | 1.732822e-10 | 1.862027e-07 | 8.543681e-08 | 6.700151e-08 |

| 编号 | Q绝对最大值 | K绝对最大值 | V绝对最大值 | O绝对最大值 | gate绝对最大值 | up绝对最大值 | down绝对最大值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| M13 | 2.484589e-09 | 1.973526e-09 | 4.590883e-12 | 2.508051e-12 | 3.945930e-09 | 3.954585e-09 | 2.354126e-09 |
| M14 | 1.425225e-08 | 1.555717e-08 | 2.066367e-11 | 1.254079e-11 | 2.837747e-09 | 1.337971e-09 | 1.146660e-09 |
| M15 | 2.089715e-07 | 3.503105e-07 | 1.083669e-10 | 1.037236e-10 | 1.456802e-07 | 3.796116e-08 | 2.175195e-08 |

三个模型的矩阵相对误差最大值依次为2.084019e-09、1.593934e-08、2.090355e-07；更细粒度的最差单元或头误差见表。三个模型的对齐后24输入误差及函数保持检查见第7.3节。

### 7.2 六层seed 1的4线程重复测量

此前为阶段测速还从头运行过同一个六层seed 1模型，带局部计时监测。其结果与M11属于同一个原模型的两次运行，不能算作第13个original模型，也不应把两次恢复参数和对齐误差混用。

| 运行 | 运行时间 秒 | 原始F查询数 | 默认20输入最大相对误差 | 线程 |
| --- | --- | --- | --- | --- |
| M11历史成功运行 | 1510.812 | 4,994,342 | 5.226158e-07 | 4 |
| 带局部计时的从头重复运行 | 1565.078 | 4,994,342 | 5.221552e-07 | 4 |

两次查询数相同，耗时约为25.18分钟和26.08分钟。带计时运行包含监测开销和当时的机器状态影响，不能据此宣称算法速度改变。该重复运行此前汇总另行生成对齐报告，编号R11。本文第4至6节的M11参数误差仍只对应历史运行保存的权重；R11结果如下，未借用M11的恢复参数或对齐结果。

| 编号 | 总体参数相对误差 | 矩阵相对误差最大值 | 头或单元相对误差最大值 | 逐元素绝对误差最大值 |
| --- | --- | --- | --- | --- |
| R11 | 3.645944e-05 | 1.309316e-04 | 1.309316e-04 | 2.163630e-04 |

| 编号 | Q单独最大相对误差 | K单独最大相对误差 | QK联合最大相对误差 | 打分矩阵数 |
| --- | --- | --- | --- | --- |
| R11 | 1.263534e-04 | 1.309316e-04 | 6.651319e-06 | 144 |

| 编号 | V相对最大值 | O相对最大值 | gate相对最大值 | up相对最大值 | down相对最大值 |
| --- | --- | --- | --- | --- | --- |
| R11 | 9.694213e-08 | 7.309825e-08 | 8.803569e-08 | 5.184949e-08 | 2.376528e-08 |

| 编号 | Q绝对最大值 | K绝对最大值 | V绝对最大值 | O绝对最大值 | gate绝对最大值 | up绝对最大值 | down绝对最大值 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R11 | 2.163630e-04 | 1.689063e-04 | 1.651264e-07 | 6.205599e-08 | 2.412123e-08 | 3.118975e-08 | 8.107023e-09 |

### 7.3 新增对齐的函数保持与文件完整性

每个新对齐网络使用独立float64前向，在种子93001生成的24个输入上比较原模型、原恢复模型和新对齐模型，长度及尺度组合与原有对齐检查一致。这是保存参数的本地评估，没有启动恢复、重新采集观测或调用原黑盒接口。恢复阶段和历史4线程性能数据保持不变，对齐的线性代数限制为单线程，不属于新的4线程恢复测速。

| 编号 | 输入数 | 对齐后相对原模型最大误差 | 对齐前后输出最大相对变化 | 不变量最大相对变化 |
| --- | --- | --- | --- | --- |
| M13 | 24 | 3.257872e-09 | 1.451510e-15 | 1.088906e-15 |
| M14 | 24 | 2.723320e-09 | 1.341389e-15 | 9.897067e-16 |
| M15 | 24 | 4.077014e-08 | 1.382686e-15 | 1.471624e-15 |
| R11 | 24 | 1.448855e-06 | 1.446035e-15 | 1.475284e-15 |

四份新对齐模型的最大输出变化为1.451510e-15，关键不变量最大变化为1.475284e-15，均通过1e-10的预设一致性检查。新生成的JSON和NPZ已重读，二者参数逐项一致。对齐前后179个受保护文件的SHA-256均相同，包含工具集清单中的源文件、四个案例的原报告和原恢复参数及对应目标参数。

[四份新对齐参数及完整逐项误差报告 ZIP](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/aligned_parameters_supplement4.zip>)。每个模型目录中有aligned_parameters.npz、aligned_network.json、transforms.json、matrix_errors.csv、component_errors.csv和forward_validation.json。

## 8 接口调用复核和历史成本

### 8.1 完整运行的实际查询接口调用次数

这里的接口调用指Python进入原生查询函数的一次调用，包括融合的G0、G1、三次差分和Jacobian查询；不包含权重装载、计数器访问和精度探针。一批中的多个输入及其多个径向节点在一次调用内执行。因此下表数值与第2节的原始F前向求值次数是两个不同口径，都有意义。

各运行报告保存的ffn.py、attention.py、order.py、quad_backend.py及run_suite.py哈希均与此前汇总复核的代码一致。按以下关系重建，不运行恢复函数。

- FFN调用数为已记录的g0_binary128_batch_call_count，加偶部求值的2×num_even_points。偶部在_complete中逐点调用value(x)和value(-x)，这些标量调用没有计入批量调用字段。
- Attention调用数为oracle_batch_calls加oracle_scalar_calls，包含融合的Jacobian调用。
- Order调用数直接取g1_sequence_queries；当前实现每个序列查询一次完整序列，并分别查询各token的单token输入，每次都是一次G1原生调用。
- 默认heldout逐个查询20个输入，因此是20次。各阶段的G0/G1等价输入数乘径向节点数，均与已存原始F计数一致。

下表全部包含默认验证。M10为最后一次续跑的接口次数，不含中断前历史次数。

| 编号 | FFN批量调用 | FFN偶部标量调用 | Attention调用 | Order调用 | heldout调用 | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| M01 | 448 | 256 | 38 | 120 | 20 | 882 |
| M02 | 448 | 256 | 38 | 120 | 20 | 882 |
| M03 | 448 | 256 | 38 | 120 | 20 | 882 |
| M04 | 888 | 384 | 38 | 120 | 20 | 1450 |
| M05 | 888 | 384 | 38 | 120 | 20 | 1450 |
| M06 | 888 | 384 | 38 | 120 | 20 | 1450 |
| M07 | 624 | 384 | 50 | 168 | 20 | 1246 |
| M08 | 624 | 384 | 50 | 168 | 20 | 1246 |
| M09 | 624 | 384 | 50 | 168 | 20 | 1246 |
| M10 | 960 | 1920 | 80 | 607 | 20 | 3587 |
| M11 | 3368 | 1920 | 80 | 607 | 20 | 5995 |
| M12 | 3368 | 1920 | 80 | 607 | 20 | 5995 |
| M13 | 636 | 432 | 38 | 120 | 20 | 1246 |
| M14 | 1056 | 768 | 54 | 207 | 20 | 2105 |
| M15 | 1872 | 1280 | 72 | 343 | 20 | 3587 |
| R11 | 3368 | 1920 | 80 | 607 | 20 | 5995 |

例如M11与R11均为5,995次原生查询接口调用，覆盖4,994,342次原始F等价前向求值。批量化与融合使两种计数有较大差异。M10为3,587次续跑调用。

### 8.2 六层seed 0的历史累计记录

已定位同一模型的中断记录和最终续跑记录，按invocation_id去重；运行组summary只是同一调用的汇总，不再重复相加。

| 记录 | 状态 | 已记录耗时 秒 | 原始F查询计数 |
| --- | --- | --- | --- |
| 中断前调用 | incomplete_interrupted | 1008.591 | 3,814,128 |
| 最终续跑调用 | success | 612.594 | 1,338,662 |
| 两个调用的记录合计 | 历史累计 | 1621.184 | 5,152,790 |

累计记录耗时约27.02分钟，排除中间暂停等待、目标生成和进程启动等案例计时之外的开销。这不是一次从头且不中断运行的耗时，也不应把续跑的612.594秒单独作为总成本。

中断记录明确注明在途原生批次可能尚未更新计数。因此5,152,790是保存计数的算术合计，不能当作实际已完成前向次数的无误差精确值。中断记录也未保存FFN结束时的完整批量调用计数，无法像成功运行那样可靠重建其原生接口调用总数。

### 8.3 此前缺失字段及本轮补齐情况

| 字段 | 当前可用数据 | 剩余限制 |
| --- | --- | --- |
| M10一次不中断从头恢复的实测耗时 | 本轮从头复测已补齐 1561.473秒 | 详见第10节 独立于历史累计记录 |
| M10中断边界的精确原始F完成次数 | 已补齐两个调用保存计数合计5,152,790 | 在途批次存在不确定性 现存记录不能消除 |
| M10的接口查询成本 | 本轮从头实测 5,995次接口调用 原始F 4,994,342次 | 旧中断调用仍不能反推 本轮无该缺口 |
| R11的1,200扩展输入评估 | 保留默认20输入验证 新增对齐24输入检查 | 未发现对应1,200输入报告 此前汇总没有重新进行扩展评估 |

M13至M15和R11的参数对齐及误差字段已经补齐。新增对齐和本地检查的原黑盒接口查询数为0，不增加历史恢复查询成本。

### 8.4 未纳入项目


k扫描和失败复现目录全部排除：A19_k_sweep_20261122、failure_reproduction_A19_seed0_20261122、failure_other_causes_20261122、failure_other_causes_k_tests_20261122、V3_other_cases_k_tests_20261122。

optimizations/six_layer_threads12属于12线程运行，按此前汇总要求排除。query_tuning属于查询微基准，ffn_v1包含FFN实现消融和部分阶段复用，均不作为新的独立完整模型纳入主表。six_layer_profile中早先被中断的全局跟踪运行不作为完成案例；仅保留第7.2节完整成功的局部计时运行。

工作区另有独立的pythia_recovery_toolkit，属于另一个架构及恢复协议；其已有报告未提供与本表相同的4线程字段确认，此前汇总未混入上述原工具集的4线程比较。

## 9 数据来源与复核位置

以下链接保留原始结果来源，并新增此前汇总独立对齐及日志复核的路径。统计快照保存误差及来源信息；新的对齐参数另存于补充目录，不覆盖任何原参数。

模型清单：[original_12_cases.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/examples/original_12_cases.json>)。

| 编号 | 成功运行记录 |
| --- | --- |
| M01 | [L2_d12_h3_r4_ff16_seed_0 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/quickstart/cases/L2_d12_h3_r4_ff16/seed_0/binary128_mixed/07c22787bb23/report.json>) |
| M02 | [L2_d12_h3_r4_ff16_seed_1 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/quickstart/cases/L2_d12_h3_r4_ff16/seed_1/binary128_mixed/07c22787bb23/report.json>) |
| M03 | [L2_d12_h3_r4_ff16_seed_2 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/quickstart/cases/L2_d12_h3_r4_ff16/seed_2/binary128_mixed/07c22787bb23/report.json>) |
| M04 | [L2_d16_h2_r8_ff24_seed_0 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L2_d16_h2_r8_ff24/seed_0/binary128_mixed/0eba404430d9/report.json>) |
| M05 | [L2_d16_h2_r8_ff24_seed_1 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L2_d16_h2_r8_ff24/seed_1/binary128_mixed/0eba404430d9/report.json>) |
| M06 | [L2_d16_h2_r8_ff24_seed_2 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L2_d16_h2_r8_ff24/seed_2/binary128_mixed/0eba404430d9/report.json>) |
| M07 | [L3_d12_h3_r4_ff16_seed_0 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L3_d12_h3_r4_ff16/seed_0/binary128_mixed/a509c57d0be1/report.json>) |
| M08 | [L3_d12_h3_r4_ff16_seed_1 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L3_d12_h3_r4_ff16/seed_1/binary128_mixed/a509c57d0be1/report.json>) |
| M09 | [L3_d12_h3_r4_ff16_seed_2 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/original_remaining6/cases/L3_d12_h3_r4_ff16/seed_2/binary128_mixed/a509c57d0be1/report.json>) |
| M10 | [L6_d20_h2_r10_ff40_seed_0 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/main6_long/cases/L6_d20_h2_r10_ff40/seed_0/binary128_mixed/fadd5d0e7ea9/report.json>) |
| M11 | [L6_d20_h2_r10_ff40_seed_1 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/main6_remaining2/cases/L6_d20_h2_r10_ff40/seed_1/binary128_mixed/fadd5d0e7ea9/report.json>) |
| M12 | [L6_d20_h2_r10_ff40_seed_2 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/main6_remaining2/cases/L6_d20_h2_r10_ff40/seed_2/binary128_mixed/fadd5d0e7ea9/report.json>) |
| M13 | [L3_d12_h2_r6_ff18_seed_20261122 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/custom_three_20261122/cases/L3_d12_h2_r6_ff18/seed_20261122/binary128_mixed/1829dcf8870e/report.json>) |
| M14 | [L4_d16_h2_r8_ff24_seed_20261122 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/custom_three_20261122/cases/L4_d16_h2_r8_ff24/seed_20261122/binary128_mixed/a88a73a6a582/report.json>) |
| M15 | [L5_d20_h2_r10_ff32_seed_20261122 report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/custom_three_20261122/cases/L5_d20_h2_r10_ff32/seed_20261122/binary128_mixed/8a55e73cd4d8/report.json>) |

各report.json同目录的configuration.json可复核恢复配置，ffn.json可复核锚点缓存复用，recovered_network.json为该次保存的恢复模型。原始12模型的后验对齐结果以parameter_alignment_20261121/results下相同结构名和seed命名的子目录关联。

参数对齐总体与分项统计：[summary.csv](<D:/Codefield/transformer/parameter_alignment_20261121/results/summary.csv>)、[all_matrix_errors.csv](<D:/Codefield/transformer/parameter_alignment_20261121/results/all_matrix_errors.csv>)、[all_component_errors.csv](<D:/Codefield/transformer/parameter_alignment_20261121/results/all_component_errors.csv>)。

QK联合统计：[qk_joint_metrics.csv](<D:/Codefield/transformer/parameter_alignment_20261121/qk_joint_metrics.csv>)；定义与既有对齐实现可查[align_saved_parameters.py](<D:/Codefield/transformer/parameter_alignment_20261121/align_saved_parameters.py>)第219至229行。每个模型的transforms.json及forward_validation.json位于对应results子目录。

对齐过程及当时输入完整性记录：[README.txt](<D:/Codefield/transformer/parameter_alignment_20261121/results/README.txt>)、[input_integrity.json](<D:/Codefield/transformer/parameter_alignment_20261121/results/input_integrity.json>)。既存记录为243个保护文件均未发生改变；此前汇总没有重做该历史审计。

original_12扩展验证：[extended_inputs_1200目录](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/extended_inputs_1200>)，四个运行组各50份seed JSON；人工网络扩展验证：[custom_three扩展目录](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/custom_three_20261122/extended_inputs_1200>)，50份seed JSON。每份JSON的cases[].full_network提供输入数及输出误差，parameter_invariants提供既存不变量误差。

4线程局部计时重复运行：[report.json](<D:/Codefield/transformer/optimizations/six_layer_profile/fresh_run_local_monitoring/cases/L6_d20_h2_r10_ff40/seed_1/binary128_mixed/fadd5d0e7ea9/report.json>)；阶段计时汇总：[summary.json](<D:/Codefield/transformer/optimizations/six_layer_profile/summary.json>)。

查询次数定义：[quad_backend.py](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/src/quad_backend.py>)中QuadOracle说明；重试与续跑计数规则：[run_suite.py](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/src/run_suite.py>)中query_accounting。

此前汇总完整精度统计快照：[Transformer恢复实验结果汇总_4线程_20261125_补充版_数据.json](<D:/Codefield/transformer/outputs/Transformer恢复实验结果汇总_4线程_20261125_补充版_数据.json>)。表格为便于阅读显示7位有效数字，秒数显示3位小数；原始完整精度保留于统计快照及链接的来源文件。


### 此前汇总新增结果

对齐汇总：[summary.csv](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/summary.csv>)、[summary.json](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/summary.json>)；详细误差：[all_matrix_errors.csv](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/all_matrix_errors.csv>)、[all_component_errors.csv](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/all_component_errors.csv>)；文件完整性：[input_integrity.json](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/input_integrity.json>)。

| 编号 | 新增对齐结果目录 |
| --- | --- |
| M13 | [L3_d12_h2_r6_ff18_seed_20261122](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/L3_d12_h2_r6_ff18_seed_20261122>) |
| M14 | [L4_d16_h2_r8_ff24_seed_20261122](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/L4_d16_h2_r8_ff24_seed_20261122>) |
| M15 | [L5_d20_h2_r10_ff32_seed_20261122](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/L5_d20_h2_r10_ff32_seed_20261122>) |
| R11 | [L6_d20_h2_r10_ff40_seed_1](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/results/L6_d20_h2_r10_ff40_seed_1>) |

对齐适配脚本：[align_saved_supplement.py](<D:/Codefield/transformer/parameter_alignment_supplement_20261125/align_saved_supplement.py>)。沿用原对齐方法，仅更改案例选择、输出目录及来源字段。没有导入或调用src中的任何恢复函数。

六层seed 0的中断报告：[interrupted report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/main6_long/cases/L6_d20_h2_r10_ff40/seed_0/binary128_mixed/fadd5d0e7ea9/invocations/20261121T035917_cc8b0ec1aa8c/report.json>)；最终报告：[successful report.json](<D:/Codefield/transformer/Transformer_Recovery_Toolkit_20261121/Transformer_Recovery_Toolkit_20261121/runs/main6_long/cases/L6_d20_h2_r10_ff40/seed_0/binary128_mixed/fadd5d0e7ea9/report.json>)。

接口计数和历史累计的完整复核快照：[audit_supplement.json](<D:/Codefield/transformer/tmp/experiment_summary_20261125/audit_supplement.json>)。


## 10 本轮查询接口次数的直接测量

### 10.1 记录方法

独立启动器在ctypes原生查询函数的调用边界记录每次进入与返回，包括原始F、融合G0/G1、三次差分、Jacobian等操作。它将完全相同的参数原样传给原函数，不修改源文件、模型系数、查询精度、采样设置或恢复公式；也不启用Python逐行跟踪。

每个调用保留连续编号、模型编号、恢复阶段、原生函数、查询种类、批量大小、token数、对应原始F等价次数、时间戳、返回码和耗时。进入与返回各写一条JSONL记录；成功返回一次才计一次完成调用。每个阶段都检查直接累计的原始F等价次数与原程序report.json中的计数相同。

“接口调用数”指跨Python与C++边界的查询次数；“原始F次数”把批量输入、径向节点和差分节点展开计数。二者都包含默认20输入验证。初始化、权重装载、精度探针和本地恢复模型前向不算黑盒查询接口调用。

本轮耗时含外部计数日志开销，只作本轮运行记录。历史耗时、历史输出误差和历史参数对齐结果均保留。

### 10.2 历史与实测接口次数对照

| 编号 | 此前推导的接口次数 | 本轮实测接口次数 | 历史原始F次数 | 本轮原始F次数 | 说明 |
| --- | --- | --- | --- | --- | --- |
| M01 | 882 | 882 | 668,396 | 668,396 | 一致 |
| M02 | 882 | 882 | 668,396 | 668,396 | 一致 |
| M03 | 882 | 882 | 668,396 | 668,396 | 一致 |
| M04 | 1,450 | 1,450 | 1,311,572 | 1,311,572 | 一致 |
| M05 | 1,450 | 1,450 | 1,311,572 | 1,311,572 | 一致 |
| M06 | 1,450 | 1,450 | 1,311,572 | 1,311,572 | 一致 |
| M07 | 1,246 | 1,246 | 929,132 | 929,132 | 一致 |
| M08 | 1,246 | 1,246 | 929,132 | 929,132 | 一致 |
| M09 | 1,246 | 1,246 | 929,132 | 929,132 | 一致 |
| M13 | 1,246 | 1,246 | 944,396 | 944,396 | 一致 |
| M14 | 2,105 | 2,105 | 1,645,022 | 1,645,022 | 一致 |
| M15 | 3,587 | 3,587 | 2,738,870 | 2,738,870 | 一致 |
| M10 | 3,587 | 5,995 | 1,338,662 | 4,994,342 | 历史为续跑 本轮从头 |
| M11 | 5,995 | 5,995 | 4,994,342 | 4,994,342 | 一致 |
| M12 | 5,995 | 5,995 | 4,994,342 | 4,994,342 | 一致 |
| R11 | 5,995 | 5,995 | 4,994,342 | 4,994,342 | 一致 |

编号与前文一致：M01至M12为original_12，M13至M15为人工网络，R11为独立重复测量。M10历史数据只包含最终续跑；本轮从头恢复，因此不能要求两者查询成本相同。其余案例应按相同配置比较。本轮计数来自实际调用日志，而非仅由旧计数公式推算。

M10比历史续跑新增2,408次接口调用、3,655,680次原始F等价求值。这与56个锚点重新采集一致：每个锚点有1,360个方向，8点差分和6个径向节点；每批32个方向，因此接口数增加56×43=2,408，原始F次数增加56×1,360×8×6=3,655,680。

### 10.3 本轮分阶段实测接口次数

恢复阶段合计只包括FFN、Attention和Order；总调用数另含默认heldout的20次。评估攻击查询成本时可采用不含默认验证的恢复阶段合计。

| 编号 | FFN | Attention | Order | 默认验证 | 恢复阶段合计 | 总调用数 |
| --- | --- | --- | --- | --- | --- | --- |
| M01 | 704 | 38 | 120 | 20 | 862 | 882 |
| M02 | 704 | 38 | 120 | 20 | 862 | 882 |
| M03 | 704 | 38 | 120 | 20 | 862 | 882 |
| M04 | 1272 | 38 | 120 | 20 | 1430 | 1450 |
| M05 | 1272 | 38 | 120 | 20 | 1430 | 1450 |
| M06 | 1272 | 38 | 120 | 20 | 1430 | 1450 |
| M07 | 1008 | 50 | 168 | 20 | 1226 | 1246 |
| M08 | 1008 | 50 | 168 | 20 | 1226 | 1246 |
| M09 | 1008 | 50 | 168 | 20 | 1226 | 1246 |
| M13 | 1068 | 38 | 120 | 20 | 1226 | 1246 |
| M14 | 1824 | 54 | 207 | 20 | 2085 | 2105 |
| M15 | 3152 | 72 | 343 | 20 | 3567 | 3587 |
| M10 | 5288 | 80 | 607 | 20 | 5975 | 5995 |
| M11 | 5288 | 80 | 607 | 20 | 5975 | 5995 |
| M12 | 5288 | 80 | 607 | 20 | 5975 | 5995 |
| R11 | 5288 | 80 | 607 | 20 | 5975 | 5995 |

### 10.4 运行时间和默认输出验证

| 编号 | 历史时间 秒 | 本轮时间 秒 | 历史默认最大相对误差 | 本轮默认最大相对误差 | 本轮状态 |
| --- | --- | --- | --- | --- | --- |
| M01 | 24.668 | 25.176 | 3.638299e-10 | 3.638299e-10 | success |
| M02 | 24.896 | 25.307 | 3.004248e-12 | 3.004248e-12 | success |
| M03 | 24.614 | 24.797 | 5.189575e-11 | 5.189575e-11 | success |
| M04 | 72.913 | 73.987 | 2.998237e-09 | 2.998237e-09 | success |
| M05 | 72.699 | 73.974 | 3.543149e-10 | 3.543149e-10 | success |
| M06 | 72.762 | 74.156 | 1.239392e-08 | 1.239392e-08 | success |
| M07 | 52.306 | 54.430 | 2.645639e-09 | 2.645639e-09 | success |
| M08 | 51.895 | 53.509 | 6.350831e-10 | 6.350831e-10 | success |
| M09 | 52.138 | 55.309 | 1.044673e-08 | 1.044673e-08 | success |
| M13 | 51.002 | 52.773 | 3.296506e-09 | 3.296506e-09 | success |
| M14 | 188.887 | 188.102 | 2.767840e-09 | 2.767840e-09 | success |
| M15 | 609.100 | 621.056 | 3.147835e-08 | 3.147835e-08 | success |
| M10 | 612.594 | 1561.473 | 3.045908e-08 | 3.045908e-08 | success |
| M11 | 1510.812 | 1564.787 | 5.226158e-07 | 5.226158e-07 | success |
| M12 | 1516.888 | 1560.145 | 3.437020e-06 | 3.437020e-06 | success |
| R11 | 1565.078 | 1552.280 | 5.221552e-07 | 5.221552e-07 | success |

### 10.5 完整性与核对结果

已完成16次独立复测。所有模型的目标哈希、4线程设置、从头采集观测、源文件未改变及分阶段计数核对：全部通过。295个受保护文件的前后SHA-256均相同。

完成案例合计接口调用数为41,652，原始F等价次数为34,032,956。这是本轮16次运行的算术合计，包含R11这次重复测量，不能当作16个互不相同的原模型。

逐次日志另经独立脚本复核：[journal_verification.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/journal_verification.json>)，检查调用进入与返回一一对应、原生返回码、各类查询节点展开计数及各阶段计数与原报告的一致性。

### 10.6 日志和原始记录

[逐次原生查询事件 JSONL](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/native_query_events.jsonl>)；[运行状态与完成结果](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/live_status.json>)；[测量协议与模型计划](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurement_protocol.json>)。

[独立计数启动器](<D:/Codefield/transformer/query_interface_measurement_20261125/measure_queries.py>)；[全部控制台进度记录](<D:/Codefield/transformer/query_interface_measurement_20261125/console.log>)。

| 编号 | 本轮原生接口计数及核对记录 |
| --- | --- |
| M01 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M01/native_interface_measurement.json>) |
| M02 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M02/native_interface_measurement.json>) |
| M03 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M03/native_interface_measurement.json>) |
| M04 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M04/native_interface_measurement.json>) |
| M05 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M05/native_interface_measurement.json>) |
| M06 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M06/native_interface_measurement.json>) |
| M07 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M07/native_interface_measurement.json>) |
| M08 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M08/native_interface_measurement.json>) |
| M09 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M09/native_interface_measurement.json>) |
| M13 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M13/native_interface_measurement.json>) |
| M14 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M14/native_interface_measurement.json>) |
| M15 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M15/native_interface_measurement.json>) |
| M10 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M10/native_interface_measurement.json>) |
| M11 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M11/native_interface_measurement.json>) |
| M12 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/M12/native_interface_measurement.json>) |
| R11 | [native_interface_measurement.json](<D:/Codefield/transformer/query_interface_measurement_20261125/runs/20261125T155755Z/measurements/R11/native_interface_measurement.json>) |

本文件历史数据及本轮实测结果的完整精度快照：[Transformer恢复实验结果汇总_4线程_接口实测_20261126_数据.json](<D:/Codefield/transformer/outputs/Transformer恢复实验结果汇总_4线程_接口实测_20261126_数据.json>)。
