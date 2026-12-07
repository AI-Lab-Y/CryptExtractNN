# S10: Real Pretrained `google/gemma-3-270m` Blocked-Gram Recovery & Precision Ablation

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A03](../architectures/A03_gemma3.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Real `google/gemma-3-270m` (`18/640`, `V=262,144`) | **Pure Discrete Black-Box (Regime I)** | Class A | FP64 `2.7–2.8e-14`, 8-dec `7.86e-10`, FP32 `1.30e-7`, BF16 `0.85–1.73e-2` (99.83–99.94% energy) | Sec. 4.5, Table 6 |

## 1. Abstract

To test external validity under authentic trained weight anisotropy, a `262,144`-token vocabulary, and a `1,605×` trained Final-RMSNorm gain spread ($\gamma_j \in [0.1875, 301.0]$, $\kappa(\mathbf{P}\mathbf{E}_{\mathrm{eff}})=470.0$), this scenario evaluates **pure discrete black-box (Regime I)** full-output recovery on the official open-weight `google/gemma-3-270m` BF16 checkpoint (`268M` parameters, `L=18, d=640`). A **blocked centered query Gram** algorithm avoids materializing a ~512 GiB $V\times V$ projector and completes in `255 s` on CPU, achieving `2.71–2.83e-14` (FP64), `7.86e-10` (8-dec logp), and `1.30e-7` (FP32 logp) with exact blind width $\hat{d}=640$. Under BF16 output rounding, raw logits fail blind width detection ($\hat{d}=2$) due to a large negative offset (`-218`), whereas BF16 log probabilities still select $\hat{d}=640$ (gap `2.39`), and fixed-rank BF16 subspaces preserve `99.83%–99.94%` of held-out centered score energy.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Random Prefixes: 768 Train / 128 Test"])
    end
    subgraph MODEL["2. Real google/gemma-3-270m (268M)"]
        EMB["Real Tied E: 262,144 × 640 (BF16)"]
        BODY["18 Layers: 5:1 SWA + QK-Norm"]
        RN{{"Real Final-RMSNorm: 1,605x Gain Spread"}}
        HEAD["TARGET · Real S = col(P·E), d = 640"]
    end
    subgraph REC["3. Multi-Precision & Blocked Gram"]
        OUT(["262k Scores: FP64 / 8-dec / FP32 / BF16"])
        GRAM("Vocab-Blocked Gram G (768×768)")
        RECON("Eigendecomp -> d_hat -> Blocked Basis")
    end
    X --> EMB --> BODY --> RN --> HEAD --> OUT --> GRAM --> RECON
    HEAD -. "Tied (no lm_head)" .-> EMB
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,GRAM,RECON known
    class EMB,HEAD target
    class OUT obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Discrete random prefixes and scalable blocked-Gram estimator · **Red** = Real `262k × 640` vocabulary subspace & width · **Amber** = Full-vocabulary score vectors across 7 precision modes.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Dual Blocked-Gram Decomposition)

When $V = 262{,}144 \gg n = 768 \ge d = 640$, forming $\mathbf{P}\in\mathbb{R}^{V\times V}$ would require ~512 GiB. Instead, accumulate the tiny $n \times n$ (`768 × 768`) centered query Gram matrix over vocabulary blocks $\widetilde{\mathbf{L}}_b$:

$$\mathbf{G} = (\mathbf{P}\mathbf{L})^{\mathsf{T}}(\mathbf{P}\mathbf{L}) = \sum_{b} \widetilde{\mathbf{L}}_b^{\mathsf{T}}\widetilde{\mathbf{L}}_b \in \mathbb{R}^{n\times n}$$

Eigendecomposing $\mathbf{G} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^{\mathsf{T}}$ yields singular values $\sigma_k = \sqrt{\max(\lambda_k, 0)}$, and each block of the $262{,}144 \times d$ left singular basis is reconstructed via $\widehat{\mathbf{U}}_b = \widetilde{\mathbf{L}}_b \mathbf{V}_{:,1:d}\mathbf{\Lambda}_{1:d}^{-1/2}$. Although trained gains span `1,605×` (raising $\kappa(\mathbf{P}\mathbf{E})=57.9$ to $\kappa(\mathbf{P}\mathbf{E}_{\mathrm{eff}})=470.0$), all coordinates are nonzero, preserving $\mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}) = \mathrm{col}(\mathbf{P}\mathbf{E})$ identically (Proposition 1(a)).

### Algorithmic Workflow

1. **Deterministic Reference Forward**: Evaluate `n=768` training and `128` held-out random prefixes (`BOS` + 7 uniform random IDs) on the authentic BF16 checkpoint tensors via deterministic FP64 NumPy (`transformers` v4.55.0 semantics).
2. **Output-Precision Modes**: Generate archived double-centered FP64 modes (raw, logp, prob) and single-centered Proposition 1(a) precision ablations (8-dec logp, FP32 logp, BF16 logp, BF16 raw).
3. **Blocked Gram & Basis Reconstruction**: Stream vocabulary blocks to build $\mathbf{G}$, compute blind $\hat{d} = \arg\max_k(\sigma_k/\sigma_{k+1})$, and reconstruct $\widehat{\mathbf{U}}$ in blocks (ground-truth weights loaded strictly post-hoc).

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ (`768` queries) | Single zero-bias pass per prefix |
| **Client Time** | $\mathcal{O}(Vn^2 + n^3)$ | Gram accumulation $\mathcal{O}(Vn^2)$ + eigendecomp $\mathcal{O}(n^3)$ + reconstruction $\mathcal{O}(Vnd)$; `255 s` CPU |
| **Client Space** | $\mathcal{O}(Vn)$ or streaming $\mathcal{O}(n^2 + V_{\mathrm{blk}}n + Vd)$ | Eliminates ~512 GiB projector |

## 4. Experimental Results

All seven output formats on `google/gemma-3-270m` (`L=18, d=640, V=262,144`, `n=768` train / `128` held-out; Table 6):

| Output Format | Blind $\hat{d}$ | Gap $\sigma_{640}/\sigma_{641}$ | $e_{\mathrm{align}}$ | $e_{\mathrm{test}}$ | Held-Out Energy ($1-e_{\mathrm{test}}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Archived FP64 oracle (double-centered Gram)* | | | | | |
| Raw logits (FP64) | `640` | `1.97e5` | `2.71e-14` | `2.55e-14` | `> 99.9999%` |
| Log probs (FP64) | `640` | `1.84e5` | `2.83e-14` | `2.50e-14` | `> 99.9999%` |
| Probs (FP64, 0 underflow) | `640` | `1.84e5` | `2.83e-14` | `2.50e-14` | `> 99.9999%` |
| *Single-centered precision ablation (fixed rank `d=640`)* | | | | | |
| Log probs (8-dec) | `640` | `1.72e5` | `7.86e-10` | `2.33e-9` | `> 99.9999%` |
| Log probs (FP32) | `640` | `1.16e5` | `1.30e-7` | `3.70e-7` | `> 99.9999%` |
| Log probs (BF16) | `640` | `2.39` | `8.53e-3` | `2.37e-2` | `99.94%` |
| Raw logits (BF16) | `2` (fails) | `1.05` | `1.73e-2` | `4.16e-2` | `99.83%` |

> **Key Takeaways & Explicit Caveats:**
> - **Gain-Spread Invariance & Remark 1 Grounding:** Without any knowledge of $\boldsymbol{\gamma}$, FP64 logp matches plain $\mathrm{col}(\mathbf{P}\mathbf{E})$ to reverse projection residual `2.39e-14` (RMS principal-angle sine `2.20e-12` across all 640 dimensions). Conversely, the `1,605×` spread confirms Remark 1 in a real checkpoint (gauge fixing would need $\ge 205{,}120$ queries and constrain only $\mathbf{P}\mathbf{E}_{\mathrm{eff}}$).
> - **BF16 Asymmetric Noise Floor:** Raw logits drop to `-218` (BF16 step `1.0`), lifting $\sigma_{641}=46.0$ above tail $\sigma_{640}\approx 37.6$ and breaking blind width detection ($\hat{d}=2$). Log probabilities shift peaks near `0` (`[-80, 0]`, step `<= 0.5`), keeping $\sigma_{641}=17.0$ so $\hat{d}=640$ survives.
> - **Caveats:** Forward arithmetic runs in FP64 NumPy (not end-to-end BF16 activations), random prefixes (`T=8`) avoid natural-text tail underflow ($\min p = 9.72\times 10^{-36}$), and Gemma 3 omits final soft-capping.

## 5. Source Code Links

- Real-checkpoint blocked-Gram recovery driver: [`code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py`](../code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py) — `SafeTensorReader` (L43), `forward_normalized` (L219), `centered_query_gram` (L406), `recover_right_subspace` (L427), `heldout_projection` (L444), `recover_mode` (L542)
- Output-precision ablation (8-dec / FP32 / BF16): [`code/verification_and_ablations/audit_gemma3_270m_ablation.py`](../code/verification_and_ablations/audit_gemma3_270m_ablation.py) — `bf16_round` (L34), `load_truth` (L41), `main` (L61)
- Mathematical unit test & result verifier: [`code/gemma3_270m_real_checkpoint/test_recovery_math.py`](../code/gemma3_270m_real_checkpoint/test_recovery_math.py) (L21), [`code/gemma3_270m_real_checkpoint/verify_results.py`](../code/gemma3_270m_real_checkpoint/verify_results.py) (L15)
