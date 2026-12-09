# Cryptanalytic Extraction of Multilayer Transformers

Xiaoen Lin, Ruijie Ma, Yi Chen, Hongbo Yu, Anyu Wang, and Xiaoyun Wang

[Cryptology ePrint Archive, Report 2026/3082](https://eprint.iacr.org/2026/3082.pdf) · [Source Code & Verification](code/README.md)

**To our knowledge, this is the first black-box recovery of all projection weights across multiple layers of a bias-free causal Transformer with pre-RMSNorm, rotary attention and SwiGLU.**

## Abstract

We consider parameter recovery when continuous inputs after embedding lookup can be freely chosen and the final residual states can be observed at high precision. We give a recovery algorithm for bias-free multilayer Transformers with random weights, pre-RMSNorm, causal multi-head softmax attention with known rotary positional embeddings, and SwiGLU feed-forward blocks. To the best of our knowledge, this is the first cryptanalytic extraction method for this class of multilayer Transformers. Our central idea is layer decoupling: scaling the input exposes a leading residual response in which all components contribute to a sum evaluated on a common normalized input. The next-order response retains component interactions needed to reconstruct an equivalent network. Under the stated dimension and reconstruction conditions, our procedure recovers an equivalent network from exact response coefficients. Query and arithmetic budgets are polynomial in the model dimensions and coefficient-estimation counts. Experiments numerically recover the full projection weights of small synthetic Transformers with up to six layers.

## Target Model Architecture

The target is a stack of bias-free, causal Transformer blocks. Each block makes two updates to the residual stream. First, RMSNorm feeds a multi-head attention sublayer that uses rotary position encoding (RoPE) on queries and keys. The attention output is added to the incoming residual. A second RMSNorm feeds a SwiGLU feed-forward network (FFN), whose output is added to the residual again.

![One Transformer block. The residual stream bypasses the attention and feed-forward sublayers and receives an update from each. The attention branch contains query, key, value and output projections. The feed-forward branch contains gate, up and down projections.](assets/residual-block.png)

## Threat Model and Recovery Goal

| Interface | Attacker capability |
|:---|:---|
| Input control | The attacker can choose the continuous input vector at every sequence position, after embedding lookup and before the first block. |
| Output access | The attacker can read the final residual vector at every sequence position, after the last block and before final normalization and vocabulary projection. |

![A sequence of chosen post-embedding vectors enters the hidden stack. Only the residual vectors leaving the last block are observable.](assets/black-box-stack.png)

The attacker knows the architecture, including layer dimensions, normalization settings, the causal mask, RoPE rotations and the activation function. The projection weights and all intermediate activations are hidden.

The recovery goal is to reconstruct all seven projection families in every layer. These are the query, key, value and output projections in attention and the gate, up and down projections in the FFN. The weights are identifiable up to transformations that preserve the network function. For example, multiplying one neuron’s up projection by a nonzero factor and dividing its down projection by the same factor leaves its output unchanged.

## Core Idea

A final residual contains contributions from many hidden layers. Layer decoupling reveals two distinct kinds of information in that residual. The leading response collects each attention head’s and each feed-forward neuron's contribution on a common normalized input. The next-order response retains the effect that an earlier component had on a later one. Together these determine the components and their places in an equivalent network under the stated conditions.

The analysis assumes exact response coefficients. Its query and arithmetic budgets are polynomial in the model dimensions and coefficient-estimation counts. The experiments below test the reconstruction in finite precision.

## Recovery Results

All seven targets were synthetic Transformers with random projection weights. The deepest had **6 layers**, hidden width **20**, two attention heads per layer and an FFN width of 40. The method recovered its 24,000 projection weights using **4,994,322 sequence queries**.

| Layers | Hidden width | Heads × head width | FFN width | Sequence queries | Max. weight error | Max. output error |
|---:|---:|:---|---:|---:|---:|---:|
| 2 | 12 | 3 × 4 | 16 | 668,376 | 3.508 × 10⁻⁹ | 5.293 × 10⁻⁹ |
| 2 | 16 | 2 × 8 | 24 | 1,311,552 | 1.181 × 10⁻⁸ | 4.521 × 10⁻⁸ |
| 3 | 12 | 2 × 6 | 18 | 944,376 | 3.955 × 10⁻⁹ | 1.941 × 10⁻⁸ |
| 3 | 12 | 3 × 4 | 16 | 929,112 | 1.467 × 10⁻⁸ | 4.356 × 10⁻⁸ |
| 4 | 16 | 2 × 8 | 24 | 1,645,002 | 1.556 × 10⁻⁸ | 1.458 × 10⁻⁸ |
| 5 | 20 | 2 × 10 | 32 | 2,738,850 | 3.504 × 10⁻⁷ | 5.513 × 10⁻⁷ |
| 6 | 20 | 2 × 10 | 40 | 4,994,322 | 2.164 × 10⁻⁴ | 2.392 × 10⁻⁵ |

*Data from Table 5.* One query evaluates one complete input sequence. Weight error is the largest absolute difference after aligning equivalent parameters. Output error is the largest absolute difference in the final residuals over 1,220 test sequences of lengths up to 11. Network evaluations and finite differences used binary128. Interpolation and matrix decompositions used binary64.
