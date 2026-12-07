# A03: Gemma 3 Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S09 / S10 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| 5:1 local/global SWA, QK-Norm, uncapped (incl. real `270M`) | Pure Black-Box (Regime I) · Grey-Box | Class A ($\mathcal{S}$, blind $\hat{d}$, precision bounds) · Class C (shift) | [S09](../scenarios/S09_gemma3_prototype_text_head.md), [S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

Gemma 3 introduces 5:1 local sliding-window / global attention and QK-Normalization while omitting final soft-capping on text heads. Evaluated on both a reduced prototype ([S09](../scenarios/S09_gemma3_prototype_text_head.md)) and the official pretrained `google/gemma-3-270m` checkpoint (`L=18, d=640, V=262,144`, `1,605×` trained RMSNorm gain spread, $\kappa(\mathbf{P}\mathbf{E}_{\mathrm{eff}})=470.0$; [S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md)), this family provides the paper's real-checkpoint external-validity anchor. **Pure discrete black-box (Regime I)** blocked-Gram recovery completes in `255 s` on CPU, achieving `2.71–2.83e-14` (FP64), `7.86e-10` (8-dec), and `1.30e-7` (FP32) with exact blind width $\hat{d}=640$. Output rounding to **BF16** breaks blind raw-logit width detection ($\hat{d}=2$) due to a large negative offset (`-218`), yet BF16 log probabilities preserve $\hat{d}=640$ and fixed-rank BF16 subspaces retain `99.83%–99.94%` held-out centered score energy.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Text Prefixes: Proto / Real 270M"])
    end
    subgraph MODEL["2. Gemma 3 Family (Real 270M Anchor)"]
        EMB["Tied E: 262,144 × 640 (No lm_head)"]
        BODY["5:1 SWA + QK-Norm + GeGLU"]
        RN{{"Real Final-RMSNorm (1,605x Spread)"}}
        HEAD["TARGET · Uncapped S & Blind d = 640"]
    end
    subgraph REC["3. Recovery & Precision Regimes"]
        OUT(["Scores: FP64 / 8-dec / FP32 / BF16"])
        ALG("Thin SVD [S09] / Blocked Gram [S10]")
        RES(["FP64-FP32 Exact · BF16 99.8-99.9%"])
    end
    X --> EMB --> BODY --> RN --> HEAD --> OUT --> ALG --> RES
    HEAD -. "Tied weights E" .-> EMB
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,ALG known
    class EMB,HEAD target
    class OUT,RES obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Discrete text queries & blocked-Gram recovery · **Red** = Real `262k × 640` vocabulary subspace & width · **Amber** = Multi-precision outputs and recovery regimes.

## 3. Core Idea, Workflow, and Complexity (Scaling to `V = 262,144`)

1. **Gain-Spread Invariance & Remark 1 Validation**: Real trained gains $\gamma_j = 1+w_j \in [0.1875, 301.0]$ amplify readout conditioning from `57.9` to `470.0` yet remain strictly nonzero, preserving $\mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}) = \mathrm{col}(\mathbf{P}\mathbf{E})$ identically (Proposition 1(a)). Simultaneously, this `1,605×` spread directly grounds Remark 1: quadratic gauge fixing ([S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md)) would require $\ge 205{,}120$ queries and fix only $\mathbf{P}\mathbf{E}_{\mathrm{eff}}$, not raw $\mathbf{E}$.
2. **Blocked Centered Query Gram ([S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md))**: Accumulating the $768 \times 768$ Gram matrix $(\mathbf{P}\mathbf{L})^{\mathsf{T}}(\mathbf{P}\mathbf{L})$ in vocabulary blocks avoids materializing a ~512 GiB $V \times V$ projector, running in $\mathcal{O}(Vn^2 + n^3)$ time and $\mathcal{O}(n^2 + V_{\mathrm{blk}}n + Vd)$ streaming space.
3. **Format-Dependent BF16 Noise Floor**: Because raw logits shift down to `-218` (BF16 spacing `1.0`), rounding noise ($\sigma_{641}=46.0$) swallows the trained tail ($\sigma_{640}\approx 37.6$) and breaks blind width selection ($\hat{d}=2$). Softmax log probabilities anchor peaks near `0` (`[-80, 0]`, spacing $\le 0.5$), keeping $\sigma_{641}=17.0$ so $\hat{d}=640$ remains detectable.

## 4. Experimental Results Summary (Prototype & Real 270M)

| Model & Output Format | Blind $\hat{d}$ | Gap | $e_{\mathrm{align}}$ | $e_{\mathrm{test}}$ | Held-Out Energy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Prototype (`6/32, V=128`, 8-dec logp; [S09](../scenarios/S09_gemma3_prototype_text_head.md)) | `32` | `> 10^8` | `5.93e-10` | — | — |
| Real 270M Raw logits (FP64; [S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md)) | `640` | `1.97e5` | `2.71e-14` | `2.55e-14` | `> 99.9999%` |
| Real 270M Logp / Prob (FP64; [S10](../scenarios/S10_gemma3_270m_real_checkpoint_head.md)) | `640` | `1.84e5` | `2.83e-14` | `2.50e-14` | `> 99.9999%` |
| Real 270M Logp (8-dec single-centered) | `640` | `1.72e5` | `7.86e-10` | `2.33e-9` | `> 99.9999%` |
| Real 270M Logp (FP32 single-centered) | `640` | `1.16e5` | `1.30e-7` | `3.70e-7` | `> 99.9999%` |
| Real 270M Logp (BF16 single-centered) | `640` | `2.39` | `8.53e-3` | `2.37e-2` | `99.94%` |
| Real 270M Raw logits (BF16 single-centered) | `2` (fails) | `1.05` | `1.73e-2` | `4.16e-2` | `99.83%` |

> **Caveats & Defense:** Real 270M forward evaluation uses deterministic FP64 NumPy over authentic BF16 weights on random `T=8` prefixes (no end-to-end BF16 activation rounding or natural-text tail underflow). Hardening requires removing full-vocabulary returns rather than relying on BF16 rounding alone.

## 5. Source Code Links

- Reduced text-head prototype: [`code/prototype_family_geglu/exp03_gemma3.py`](../code/prototype_family_geglu/exp03_gemma3.py) (SiLU control: [`code/prototype_family_silu_control/exp03_gemma3.py`](../code/prototype_family_silu_control/exp03_gemma3.py))
- Real `google/gemma-3-270m` blocked-Gram recovery & tests: [`code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py`](../code/gemma3_270m_real_checkpoint/run_gemma3_full_output_recovery.py) (L43–L621), [`code/gemma3_270m_real_checkpoint/test_recovery_math.py`](../code/gemma3_270m_real_checkpoint/test_recovery_math.py) (L21), [`code/gemma3_270m_real_checkpoint/verify_results.py`](../code/gemma3_270m_real_checkpoint/verify_results.py) (L15)
- Output-precision ablation (8-dec / FP32 / BF16): [`code/verification_and_ablations/audit_gemma3_270m_ablation.py`](../code/verification_and_ablations/audit_gemma3_270m_ablation.py) (L34–L61)
