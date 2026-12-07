# A01: Pre-LN Bidirectional BERT Encoder — Recovery Profile & Boundaries

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios B01 / B08](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Variant Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Pre-LN (`X + Attn(LN(X))`, `X + FFN(LN(X))`), exact GELU, affine LN ($\epsilon=10^{-5}$), no trailing encoder LN | Continuous-Input Black-Box (FP64) · Owner Structural Audit | Full effective backbone (continuous oracle only); uniform final-FFN bias leak (discrete MLM) | [B01](../scenarios/B01_preln_continuous_end_to_end.md), [B08](../scenarios/B08_preln_vs_postln_structural_controls.md) |

## 1. Abstract

The **Pre-LN bidirectional BERT encoder** places LayerNorm inside each residual branch (`X <- X + Attn(LN(X))`, `X <- X + FFN(LN(X))`) rather than after residual additions. This structural difference drives two major security findings across `method_summary/`. First, under an idealized **continuous-input FP64 residual-state oracle** ([B01](../scenarios/B01_preln_continuous_end_to_end.md)), radial large-scale extrapolation cleanly decouples the $G_0$ and $G_1$ residual terms, enabling full end-to-end effective parameter extraction (`2.09e-7` to `7.25e-7` param error) on shallow narrow encoders (`L=1,2`, `d=16`) — subject to a hard tangent-space rank wall $m = L d_{\mathrm{ff}} \le d-2$ and steep $\mathcal{O}(d^7)$ client complexity that blocks scaling beyond `d=16`, `L=2`, or `H_tot >= 6`. Second, when wrapped with a discrete MLM head ([B08](../scenarios/B08_preln_vs_postln_structural_controls.md)), the absence of a trailing Post-LN exposes uniform final-FFN bias shifts (`0.58417` raw logit change vs. `2.22e-15` in Post-LN) while key-bias and gauge symmetries remain strictly invisible.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Access Regimes (Continuous vs. Discrete)"]
        X1(["Continuous FP64 States (B01)"])
        X2(["Discrete Masked Pairs (B08)"])
    end

    subgraph MODEL["2. Pre-LN Bidirectional BERT Encoder"]
        LN["Pre-LN Before Attn & FFN Sublayers"]
        ATTN["TARGET (B01) · Attn M_h, u_h, M_OV"]
        FFN["TARGET (B01) · FFN G, b, D (m<=d-2)"]
        NO_LN{{"No Final Encoder LN After Last FFN"}}
    end

    subgraph REC["3. Extraction Surface & Hard Limits"]
        OUT1(["Full Final Residual Matrix f(X)"])
        SOL1("B01: 4-Scale -> VarPro -> Hessian -> G1")
        OUT2(["Augmented MLM Logits / Probs"])
        SOL2("B08: Shift Leaks 0.584; Bidir TV <=0.75")
        WALL["LIMIT · m<=d-2, L<=2, d<=16, H_tot<6"]
    end

    X1 --> LN --> ATTN --> FFN --> NO_LN
    X2 --> LN
    NO_LN --> OUT1 --> SOL1
    NO_LN --> OUT2 --> SOL2
    SOL1 -. "Breaks beyond small scale" .-> WALL

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X1,X2,SOL1,SOL2 known
    class ATTN,FFN target
    class OUT1,OUT2 obs
    class WALL neg
    class LN,NO_LN internal
```

> **Legend:** **Blue** = Attacker inputs & recovery/audit pipelines · **Red** = Full continuous-oracle backbone targets · **Amber** = Returned continuous residual or discrete MLM outputs · **Pink dashed** = Hard mathematical and empirical scaling walls.

## 3. Core Idea, Workflow, and Derived Complexity (Cross-Scenario Synthesis)

1. **Continuous Radial Asymptotics ([B01](../scenarios/B01_preln_continuous_end_to_end.md))**: Pre-LN's residual identity branch makes $f(\eta X) - \eta X = G_0(X) + \eta^{-1}G_1(X) + \mathcal{O}(\eta^{-2})$ accessible via a 4-scale Vandermonde fit in mean-zero hypersphere coordinates ($d_b = d-1$).
   - **Attention stage**: Two-token circular scans fit each head's nonlinear softmax scalars via beam + VarPro LM, reject alias minima via dual invariants $(A_h, a_h)$, match $M_{OV,h}$ across base points via Hungarian assignment, and solve stacked linear equations for $(M_h, u_h)$.
   - **FFN stage**: Even/odd spherical probes recover gradient-corrected tangent Hessians ($d_b \times d_b$), separate $m = L d_{\mathrm{ff}}$ neurons by joint diagonalization (**requiring $m \le d-2$**), fit $\mathrm{gelu}''$ curves, and resolve signs using $\mathrm{gelu}(-u) = \mathrm{gelu}(u) - u$.
   - **Order & assembly**: Linear least squares on $G_1$ identifies sublayer precedence and cumulative constants $\bar{\kappa}_j$, reconstructing exact finite-$\epsilon$ (`1e-5`) Pre-LN behavior.
2. **Derived Total Complexity (Continuous Oracle, [B01](../scenarios/B01_preln_continuous_end_to_end.md))**:
   - **Logical Sequence Queries**: $\Theta(d^2 q_\theta + d^3 n_{\mathrm{pts}} + N_{\mathrm{ord}})$ (batched into $\Theta(d^2)$ oracle calls via `segments`).
   - **Client-Side Time**: $\mathcal{O}\bigl(d^7 + H_{\mathrm{tot}} d^6 + d^2 R_{\mathrm{att}} I_{\mathrm{vp}}(q_\theta H_{\mathrm{tot}}^2 d + H_{\mathrm{tot}}^3) + d N_{\mathrm{ord}} N_{\mathrm{comp}}^4\bigr)$, where $N_{\mathrm{comp}} = H_{\mathrm{tot}} + m$.
   - **Client-Side Space**: $\mathcal{O}\bigl(d^4 + d N_{\mathrm{ord}}(N_{\mathrm{comp}}^2 + N_{\mathrm{comp}} d)\bigr)$.
3. **Discrete MLM Structural Contrast ([B08](../scenarios/B08_preln_vs_postln_structural_controls.md))**: When a standard tied MLM head wraps Pre-LN (`2/12, V=32`), no discrete-token full-backbone extractor exists — only the $(d-1)$-dim affine MLM head leaks blindly (`4.00e-15` raw / `2.22e-15` logp residual). However, unlike Post-LN, Pre-LN does **not** apply a final encoder LN after its last FFN, so uniform final-FFN bias perturbations $+c\mathbf{1}$ propagate directly into the MLM dense layer (`0.58417` logit shift).
4. **Why Pre-LN Continuous Extraction Does Not Transfer to Real BERT**: Official BERT checkpoints use Post-LN (no pure radial identity branch), have $L d_{\mathrm{ff}} \gg d-2$ (e.g., `BERT-Tiny` has $m = 1024 \gg 126$; `BERT-Base` has $m = 36{,}864 \gg 766$), and expose discrete token IDs rather than continuous FP64 residual matrices.

## 4. Experimental Results Summary

| Scenario | Model Scale | Access Regime | Headline Metric | Operational Boundary |
| :---: | :--- | :--- | :--- | :--- |
| [B01](../scenarios/B01_preln_continuous_end_to_end.md) | `L=1, d=16, H=4, d_ff=8` | Continuous FP64 Oracle | Max param **`2.088e-7`**, max out **`5.462e-7`** (`1,200` tests) | Requires continuous $X\in\mathbb{R}^{d\times n}$, FP64, $m\le d-2$ |
| [B01](../scenarios/B01_preln_continuous_end_to_end.md) | `L=2, d=16, H=2, d_ff=4` | Continuous FP64 Oracle | Max param **`7.246e-7`**, max out **`1.074e-6`** (`1,200` tests) | Verified ceiling (`L=3`, `d=20`, `H_tot>=6` all fail) |
| [B08](../scenarios/B08_preln_vs_postln_structural_controls.md) | `L=2, d=12, H=3, d_ff=24, V=32` | Discrete MLM Controls | Right-neighbor TV `0.113–0.751`; uniform final-FFN shift **`0.58417`** | Key bias still invisible (`< 2.5e-15`); no blind body recovery |

> **Hardening Guidance:** Never expose continuous post-embedding input endpoints or unmasked internal hidden states. Even if Pre-LN is deployed behind a discrete MLM API, remember that final-FFN uniform bias shifts are observable unless a final Post-LN (or final RMSNorm/LN) precedes the readout.

## 5. Source Code Links

- Continuous Pre-LN extraction suite: [`code/preln_continuous_extraction/bert_core.py`](../code/preln_continuous_extraction/bert_core.py) (`PreLNBert` L25, `scaling_fit` L91, `scan_fit_beam` L184), [`code/preln_continuous_extraction/e2e.py`](../code/preln_continuous_extraction/e2e.py) (`Oracle` L16, `EquivModel` L101), [`code/preln_continuous_extraction/attn_recover2.py`](../code/preln_continuous_extraction/attn_recover2.py) (`recover_attention` L134, `solve_Mu` L203), [`code/preln_continuous_extraction/ffn_recover2.py`](../code/preln_continuous_extraction/ffn_recover2.py) (`joint_diag` L66, `recover_ffn2` L162), [`code/preln_continuous_extraction/order_recover.py`](../code/preln_continuous_extraction/order_recover.py) (`recover_order` L54), [`code/preln_continuous_extraction/assemble.py`](../code/preln_continuous_extraction/assemble.py) (`assemble_multi` L7), [`code/preln_continuous_extraction/run_generic.py`](../code/preln_continuous_extraction/run_generic.py) (`main` L38)
- Matched discrete Pre-LN controls: [`code/bert_structural_audits/bert_paired_controls.py`](../code/bert_structural_audits/bert_paired_controls.py) (`MaskedFixture` L22, `run_seed` L76), [`code/bert_structural_audits/cases_mlm.py`](../code/bert_structural_audits/cases_mlm.py) (`_masked_case` L12)
