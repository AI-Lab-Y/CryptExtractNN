# 从末位置 logits 恢复预训练 GPT-2 small（124M）的全部规范参数

Shi Tang and Sunan Wang · Shandong University · 2026-12-07 · [arXiv:2612.10948v1](https://arxiv.org/abs/2612.10948v1)

## 中文

**Decoder-only · 场景 2（强输入 + 输出分数）· 真实模型 · 实验结果**

| 研究对象 | 威胁场景 | 攻击目标 | 核心结果 | 实验条件 / 成本 | 资源 / 论文 |
| --- | --- | --- | --- | --- | --- |
| 公开预训练 GPT-2 small（124M） | 场景 2 · 强输入 + 输出分数 | 全部 12 层的规范参数、1,024 个位置向量和 50,257 个词元的输出读出 | 全部 12 层的 144 个注意力头和 36,864 个 GELU 神经元均恢复并正确归层。WikiText-103 的 204,800 个测试位置上，两个模型的下一词元首选预测全部一致。 | 嵌入查表后输入连续向量，只读取末位置的 50,257 个 FP64 logits。750,623,012 次查询，单张 NVIDIA A100 约 15 小时。 | [arXiv:2612.10948](https://arxiv.org/abs/2612.10948) |

**全部 12 层完整恢复。** 在公开预训练的 GPT-2 small 上，作者从末位置 logits 恢复了全部 12 层的规范参数，144 个注意力头和 36,864 个 GELU 神经元均归入原来的层。恢复范围还覆盖子层偏置、1,024 个位置向量和全部 50,257 个词元的输出读出。嵌入查表后输入连续向量，只读取末位置的 50,257 个 FP64 logits。750,623,012 次查询，单张 NVIDIA A100 约 15 小时。[第 2.3–2.4 节](https://arxiv.org/html/2612.10948v1#S2.SS3) · [第 6 节](https://arxiv.org/html/2612.10948v1#S6) · [第 6.3 节](https://arxiv.org/html/2612.10948v1#S6.SS3)

| 评价对象 | 论文报告的结果 |
| --- | --- |
| 层归属 | 144 个头、36,864 个神经元全部归入正确的层。 |
| 参数精度 | 层内匹配后，头、神经元、输出层、位置向量的最大相对误差依次为 5.5 × 10⁻⁷、8.7 × 10⁻⁵、6.2 × 10⁻¹³、2.8 × 10⁻⁴。 |
| 文本预测 | WikiText-103 测试集 200 段文本，每段 1,024 个词元。两模型在 204,800 个位置的首选词元全部一致。 |
| 困惑度 | 原模型 29.019883，恢复模型 29.019876。论文报告相对差 2.2 × 10⁻⁷。 |
| 分数差异 | 在上述位置，logits 相对误差的中位数为 7.1 × 10⁻⁷，最大值为 9.5 × 10⁻³。 |

**证据与边界。** 参数比较采用论文的规范表示与逐项归一化，公开权重仅用于事后参数评分。文本生成示例使用原输入词嵌入表，一次 80 词元续写完全一致。“全参数”描述从嵌入后向量到 logits 的模型。原始检查点中等价参数的不同表示超出该接口的辨识范围。较低精度、受限输出接口及更大模型的效果仍待验证。[表 2、第 6.2 节及图 5](https://arxiv.org/html/2612.10948v1#S6.SS2) · [第 7 节](https://arxiv.org/html/2612.10948v1#S7)

**与站内条目的关系。** LP08 在同一预训练模型上以原生 FP32 报告部分恢复，按其统计口径覆盖约 52% 的规范自由度。LP10 在 1–6 层随机权重的 GPT-2 类模型上报告完整恢复。本条目记录真实预训练 GPT-2 small 在 FP64 输出下全部 12 层的完整恢复。[LP08](https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP08_gpt2_small_real_fp32_logits.md) · [LP10](https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP10_gpt2_toy_tied_fp32_e2e.md)

## English

### Recovering all canonical parameters of pretrained GPT-2 small (124M) from final-position logits

**Decoder-only · Scenario 2 (strong input + logits) · Real model · Experimental result**

| Target model | Scenario | Attack target | Headline result | Conditions / cost | Resources |
| --- | --- | --- | --- | --- | --- |
| Public pretrained GPT-2 small (124M) | Scenario 2 · Strong input + logits | Canonical parameters of all 12 blocks, 1,024 position vectors, and the readout for all 50,257 tokens | All 144 heads and 36,864 GELU neurons were recovered and assigned to their correct blocks across all 12 blocks. Top-1 next-token predictions matched at all 204,800 WikiText-103 test positions. | Continuous inputs after token lookup, with only the 50,257 final-position FP64 logits returned. 750,623,012 queries and about 15 hours on one NVIDIA A100. | [arXiv:2612.10948](https://arxiv.org/abs/2612.10948) |

**All 12 blocks were fully recovered in canonical form.** On the released pretrained GPT-2 small weights, the authors recovered all 144 attention heads and 36,864 GELU neurons and assigned each to its original block. Recovery also covered sublayer biases, 1,024 position vectors and the readout for all 50,257 tokens. Continuous inputs after token lookup, with only the 50,257 final-position FP64 logits returned. 750,623,012 queries and about 15 hours on one NVIDIA A100. [Sections 2.3–2.4](https://arxiv.org/html/2612.10948v1#S2.SS3) · [Section 6](https://arxiv.org/html/2612.10948v1#S6) · [Section 6.3](https://arxiv.org/html/2612.10948v1#S6.SS3)

| Measure | Reported result |
| --- | --- |
| Block assignment | All 144 heads and 36,864 neurons were assigned to their correct blocks. |
| Parameter accuracy | After within-block matching, maximum relative errors were 5.5 × 10⁻⁷ for heads, 8.7 × 10⁻⁵ for neurons, 6.2 × 10⁻¹³ for the output layer and 2.8 × 10⁻⁴ for position vectors. |
| Text predictions | Both models chose the same top-ranked token at all 204,800 positions across 200 WikiText-103 test sequences of 1,024 tokens each. |
| Perplexity | 29.019883 for the original model and 29.019876 for the recovered model. The paper reports a relative difference of 2.2 × 10⁻⁷. |
| Score differences | Median relative logit error was 7.1 × 10⁻⁷ and the maximum was 9.5 × 10⁻³ across those positions. |

**Evidence and scope.** Parameter comparisons use the paper’s canonical representation and item-specific normalization. Public weights served as a reference for post-extraction parameter scoring. The generation example reused the original input token embeddings and matched one 80-token continuation. The full-parameter claim applies to the vector-to-logit model up to functional equivalence. The authors leave lower precision, restricted outputs and larger models open. [Table 2, Section 6.2 and Figure 5](https://arxiv.org/html/2612.10948v1#S6.SS2) · [Section 7](https://arxiv.org/html/2612.10948v1#S7)

**Related results.** LP08 reports partial recovery on the same pretrained model in native FP32, covering about 52% of the canonical degrees of freedom by its accounting. LP10 reports full recovery on randomly weighted GPT-2-style models with one to six blocks. This result covers all 12 blocks of pretrained GPT-2 small with FP64 outputs. [LP08](https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP08_gpt2_small_real_fp32_logits.md) · [LP10](https://github.com/AI-Lab-Y/CryptExtractNN/blob/main/catalog/low-precision-extraction/scenarios/LP10_gpt2_toy_tied_fp32_e2e.md)

## BibTeX

```bibtex
@misc{tang2026fullparameter,
  author = {Shi Tang and Sunan Wang},
  title = {Full-parameter Extraction of {GPT-2}},
  year = {2026},
  eprint = {2612.10948},
  archivePrefix = {arXiv},
  primaryClass = {cs.CR},
  url = {https://arxiv.org/abs/2612.10948}
}
```
