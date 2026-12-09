# Extracting Parameters from Deep Transformers

Xiaoen Lin, Ruijie Ma, Jiaming Liu, Yi Chen, Hongbo Yu, Anyu Wang, and Xiaoyun Wang

[arXiv:2612.10685](https://arxiv.org/abs/2612.10685) · [Source Code](code/README.md)

**End-to-end recovery with float64 forward evaluations reached 24 layers at hidden width 32 and 12 layers at hidden width 128.**

## Abstract

We recover the attention and feed-forward projection matrices of a deep causal Transformer, up to the transformations that leave its function unchanged, from chosen post-embedding inputs and final residual vectors. Previous work recovered one block and shallow stacks, the deepest with six layers. We separate attention heads from short sequences by exploiting the low rank of their value–output maps, and identify SwiGLU neurons from the first- or second-order variation of the leading response. The components are then fitted together, and the layer order follows from head–neuron interactions with one unknown per pair, which permits a matrix-free solve. Several steps are nonlinear searches whose success we verify numerically rather than prove. Under the separation conditions stated in the paper, binary64 forward evaluations recovered every projection in every layer and assigned every head and neuron to its layer, for randomly initialized pre-RMSNorm Transformers with rotary position encoding from 12 to 24 layers at hidden width 32 and from 8 to 12 layers at hidden width 128, the largest with 1.97 million weights. The largest errors were 8.10 × 10⁻⁶ in the aligned weights and 1.04 × 10⁻⁶ in held-out outputs.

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

The leading residual response makes it possible to identify components before their layer labels are known. Low-rank value–output maps distinguish attention heads. Once the attention contribution is accounted for, first- or second-order changes in the remaining response identify the feed-forward neurons. Interactions between heads and neurons then determine the layer assignments through a system that can be solved without storing its full matrix.

An optional joint fit refines the components before layer assignment. The width-128 runs skipped this step. All configurations used a final fit of the assembled network. Several component searches are supported by these experiments and have no general convergence guarantee.

## Recovery Results

The deepest random model recovered had **24 layers at width 32** (208,896 projection weights). The largest by parameter count had **12 layers at width 128** (1,966,080 projection weights). Both used float64 forward evaluations.

![Two experimentally recovered random Transformers in float64. The deepest has 24 layers, width 32 and 208,896 weights. The largest by parameter count has 12 layers, width 128 and 1,966,080 weights.](assets/float64-scale.png)

At width 32 we tested depths of **12, 16, 20 and 24 layers**, with four heads of width 8 and 48 FFN neurons per layer. At width 128 we tested **8 and 12 layers**, with eight heads of width 16 and 256 FFN neurons per layer. Projection weights were sampled independently from centered Gaussian distributions. Ground-truth weights were used only for scoring.

| Layers | Hidden width | Projection weights | Queries (millions) | Max. weight error | Max. output error |
|---:|---:|---:|---:|---:|---:|
| 12 | 32 | 104,448 | 4.49 | 1.21 × 10⁻⁶ | 1.19 × 10⁻⁷ |
| 16 | 32 | 139,264 | 7.51 | 1.92 × 10⁻⁶ | 1.99 × 10⁻⁷ |
| 20 | 32 | 174,080 | 11.18 | 3.66 × 10⁻⁶ | 3.24 × 10⁻⁷ |
| 24 | 32 | 208,896 | 15.69 | 8.10 × 10⁻⁶ | 4.99 × 10⁻⁷ |
| 8 | 128 | 1,310,720 | 6.99 | 1.31 × 10⁻⁷ | 2.01 × 10⁻⁷ |
| 12 | 128 | 1,966,080 | 13.72 | 3.93 × 10⁻⁷ | 1.04 × 10⁻⁶ |

*Data from Table 6.* A query is one forward evaluation of a complete sequence. Weight error is the maximum absolute difference over all projection entries after alignment for function-preserving transformations. Output error is the maximum absolute difference across positions and coordinates on 1,220 independent test sequences of lengths 1–11. When a configuration had multiple random targets, each column reports its maximum over those targets.

Every tested target in the table met the structural checks and the **10⁻⁵** criterion for both errors. The largest aligned weight deviation occurred in the 24-layer model (**8.10 × 10⁻⁶**). The largest held-out output deviation occurred in the width-128, 12-layer model (**1.04 × 10⁻⁶**). Performance on trained model weights remains open.
