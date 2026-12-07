# B01: Pre-LN Bidirectional BERT — Continuous Residual-State End-to-End Extraction

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A01](../architectures/A01_preln_bert_encoder.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Recovery Scope | Headline Result | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Pre-LN BERT (`L=1,2`, `d=16`, GELU, affine LN) | **Continuous-Input Black-Box Oracle (FP64)** | Complete effective backbone (within interface) | `L=1`: param `2.09e-7`, out `5.46e-7`; `L=2`: param `7.25e-7`, out `1.07e-6` | `BERT/bert_extraction_repro/`, Slides (44 pp.) |

## 1. Abstract

For a synthetic **Pre-LN bidirectional encoder** accepting arbitrary continuous post-embedding matrices $X \in \mathbb{R}^{d\times n}$ and returning full final residual vectors in FP64 (with no tokenizer, embedding table, or MLM head), a multi-stage cryptanalytic pipeline recovers a complete **functionally-equivalent effective parameterization** in centered hypersphere coordinates ($d_b = d-1$). Large-scale radial extrapolation isolates the zeroth- and first-order residual expansions $G_0, G_1$; circular two-token VarPro scans with dual-invariant consensus recover all attention heads $\{M_h, u_h, M_{OV,h}\}$; spherical even/odd probes, tangent-space joint diagonalization, and $\mathrm{gelu}''$ curve fitting recover all $m = L d_{\mathrm{ff}}$ FFN neurons (requiring hard dimension bound $m \le d-2$); and $G_1$ precedence fitting recovers sublayer order and per-sublayer constants. Verified end-to-end on `L=1, d=16, H=4, d_ff=8` and `L=2, d=16, H=2, d_ff=4` (`seed=0`), while explicitly documenting failures at `L=3`, `d=20`, and `>= 6` heads.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Continuous Black-Box Oracle (FP64)"]
        X(["Continuous Inputs X in R^(d×n)"])
        K("Known: L, d, H, d_ff, GELU, eps=1e-5")
    end

    subgraph MODEL["2. Target Pre-LN Bidirectional Encoder"]
        ATTN["TARGET · L Layers Attn (M_h, u_h, M_OV)"]
        FFN["TARGET · L Layers FFN (G, b, D; m<=d-2)"]
        ORD["TARGET · Sublayer Order & Per-Sublayer C_k"]
    end

    subgraph REC["3. Five-Stage Cryptanalytic Pipeline"]
        OUT(["Returned Final Residual Matrix f(X)"])
        S1("1. 4-Scale Vandermonde Fit -> G0 & G1")
        S2("2. Circular VarPro + Consensus -> Attn")
        S3("3. Spherical Hessian + Joint Diag -> FFN")
        S4("4. G1 Precedence LS -> Order & Consts")
    end

    X --> ATTN --> FFN --> ORD --> OUT --> S1
    S1 --> S2 --> S4
    S1 --> S3 --> S4
    K -. "Defines centered basis B & eps" .-> S4

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    class X,K,S1,S2,S3,S4 known
    class ATTN,FFN,ORD target
    class OUT obs
```

> **Legend:** **Blue** = Continuous oracle inputs, public metadata, and 5-stage solver · **Red** = Complete effective Pre-LN backbone targets · **Amber** = Full continuous final residual output.

## 3. Core Idea, Workflow, and Derived Complexity

### Mathematical Principle

Because LayerNorm erases mean and scale in the radial limit, queries are parameterized in mean-zero hypersphere coordinates $X = \mathbf{B}\mathbf{x}$ ($\mathbf{B}\in\mathbb{R}^{d\times d_b}$, $d_b = d-1$, $\|\mathbf{x}\|_2 = R = \sqrt{d}$). Evaluating $f(\eta X) - \eta X$ at four scales $\eta_k \propto \{1, 2, 4, 8\}$ yields the asymptotic expansion:

$$f(\eta X) - \eta X = G_0(X) + \eta^{-1} G_1(X) + \mathcal{O}(\eta^{-2})$$

- **Single-token $G_{0,1}(x)$**: All attention softmax weights collapse to $1$, yielding $\sum_h M_{OV,h} x + \sum_{j=1}^m D_{:,j}\mathrm{gelu}(g_j^{\mathsf{T}}x + b_j) + c_0$.
- **Two-token difference $\Delta(x,y) = G_{0,2}(x,y)_{\mathrm{last}} - G_{0,1}(y)$**: Equals $\sum_{h=1}^{H_{\mathrm{tot}}} \sigma\bigl(w_h^{\mathsf{T}}(x-y)\bigr) M_{OV,h}(x-y)$ with $w_h = M_h^{\mathsf{T}}y + u_h$. Along circle $x(\theta) = y\cos\theta + z\sin\theta$, each head reduces to two nonlinear scalars $(a_h, b_h)$ fitted by Variable Projection (VarPro); at fixed $y$, genuine fits preserve both $A_h = M_{OV,h}y$ and $a_h = w_h^{\mathsf{T}}y$, filtering alias minima by majority consensus.
- **Spherical FFN Hessians**: Subtracting recovered attention leaves pure GELU sums. Even/odd radial probes extract gradient-corrected tangent Hessians $H_r = \sum_{j=1}^m s_{rj} q_j q_j^{\mathsf{T}} + c_r I$ ($r=1,\dots,d$), which are separated by joint diagonalization (requiring $m \le d_b - 1 = d - 2$), matched across anchors by output signatures, fitted against $c_j(a) = \mu_j \mathrm{gelu}''(g_j^{\mathsf{T}}x_a + b_j)\|P_a g_j\|^2$, and sign-disambiguated using $\mathrm{gelu}(-u) = \mathrm{gelu}(u) - u$.
- **Sublayer Ordering & Finite-$\epsilon$ Assembly**: $G_1(X) = \sum_{i\prec j} D\Psi_j(X)[\Psi_i(X)] + \sum_j D\Psi_j(X)[\bar{\kappa}_j]$ forms a linear system for pairwise precedence $\theta_{ij}\in\{0,1\}$ and cumulative preceding constants $\bar{\kappa}_j$. Longest-path ranking groups sublayers, differencing $\bar{\kappa}$ recovers per-sublayer constants $C_k$, and assembly preserves exact LN $\epsilon=10^{-5}$.

### Algorithmic Workflow

1. **Scaling Oracle**: Fit degree-3 Vandermonde system over 4 scales ($\mathrm{base}=10^3$ for $G_0$, $3\times 10^3$ for $G_1$) using `segments` batching to isolate independent 1- or 2-token sequences.
2. **Attention Recovery (`attn_recover2.py`)**: Across $N_{\mathrm{grp}} \in [d_b+4, G_{\max}]$ base points $y$, scan $n_z = d_b+2$ tangent directions ($q_\theta = 48$ angles + midpoint validation), apply beam + VarPro LM (`restarts=40`), enforce $(A_h, a_h)$ consensus, match $M_{OV,h}$ across groups via Hungarian assignment, and solve stacked linear systems for $(M_h, u_h)$.
3. **FFN Recovery (`ffn_recover2.py`)**: Sample $N_{\mathrm{anc}} = (4 \text{ or } 6)d_b + 16$ spherical anchors with $n_{\mathrm{dir}} = d_b(d_b+1)/2 + 8$ directions and $n_{\mathrm{pts}} = 4$ step sizes; solve tangent Hessians, run joint diagonalization (+ high-rank LM refinement when $m > 0.75(d-2)$), match signatures, fit $m$ curves (requiring $\ge 2(d_b+2)$ consistent anchors), and resolve signs/total constant $c_0$ on 300 spherical points.
4. **Order & Assembly (`order_recover.py`, `assemble.py`)**: Query $N_{\mathrm{ord}}$ (`100–120`) spherical $G_{1,1}$ samples, solve linear least squares for $(\theta, \bar{\kappa})$, group sublayers by longest-path rank, and assemble `EquivModel` with exact $\epsilon=10^{-5}$.

### Derived Complexity *(Derived from source implementation; original notes did not state asymptotic bounds)*

Let $d_b = d-1$, $H_{\mathrm{tot}} = LH$, $m = L d_{\mathrm{ff}} \le d-2$, $N_{\mathrm{comp}} = H_{\mathrm{tot}} + m$, $N_{\mathrm{grp}} = \Theta(d)$ base groups, $N_{\mathrm{att}} = \Theta(d)$ scan attempts/group (up to $5(d_b+2)$), $q_\theta = 48$ angles, $N_{\mathrm{anc}} = \Theta(d)$ FFN anchors, $n_{\mathrm{dir}} = \Theta(d^2)$ probe directions/anchor, $n_{\mathrm{pts}} = 4$ radii, $R_{\mathrm{att}}$ VarPro restarts (`40`), $I_{\mathrm{vp}}$ LM evals (`<=200`), and $N_{\mathrm{ord}}$ order samples (`100–120`):

| Stage | Logical Sequence Queries (4 scales/eval) | Client-Side Time | Client-Side Space |
| :--- | :--- | :--- | :--- |
| **Attention Stage** | $4 N_{\mathrm{grp}} N_{\mathrm{att}} (1 + 2 q_\theta) = \Theta(d^2 q_\theta)$ *(batched: $\Theta(d^2)$ calls)* | Scans: $\mathcal{O}\bigl(d^2 R_{\mathrm{att}} I_{\mathrm{vp}}(q_\theta H_{\mathrm{tot}}^2 d + H_{\mathrm{tot}}^3)\bigr)$ + `solve_Mu`: $\mathcal{O}(H_{\mathrm{tot}} d^6)$ | $\mathcal{O}(N_{\mathrm{grp}} d^3 + H_{\mathrm{tot}} d^2) = \mathcal{O}(d^4)$ |
| **FFN Stage** | $8 N_{\mathrm{anc}} (n_{\mathrm{pts}}+1) n_{\mathrm{dir}} + 1200 = \Theta(d^3 n_{\mathrm{pts}})$ *(batched: $\Theta(d)$ calls)* | Per-anchor Hessian LS $\mathcal{O}(d^6)$ × $N_{\mathrm{anc}} = \mathcal{O}(d^7)$ + joint diag / curve LM | $\mathcal{O}(N_{\mathrm{anc}} d^3 + d^4) = \mathcal{O}(d^4)$ |
| **Order & Assembly** | $4 N_{\mathrm{ord}}$ *(4 batched calls)* | Dense LS on $(d N_{\mathrm{ord}})\times (N_{\mathrm{comp}}^2 + N_{\mathrm{comp}} d)$: $\mathcal{O}\bigl(d N_{\mathrm{ord}}(N_{\mathrm{comp}}^2 + N_{\mathrm{comp}} d)^2\bigr)$ | $\mathcal{O}\bigl(d N_{\mathrm{ord}}(N_{\mathrm{comp}}^2 + N_{\mathrm{comp}} d)\bigr)$ |
| **Total (Dominant)** | **$\Theta(d^2 q_\theta + d^3 n_{\mathrm{pts}} + N_{\mathrm{ord}})$** | **$\mathcal{O}\bigl(d^7 + H_{\mathrm{tot}} d^6 + d^2 R_{\mathrm{att}} I_{\mathrm{vp}}(q_\theta H_{\mathrm{tot}}^2 d + H_{\mathrm{tot}}^3) + d N_{\mathrm{ord}} N_{\mathrm{comp}}^4\bigr)$** | **$\mathcal{O}\bigl(d^4 + d N_{\mathrm{ord}}(N_{\mathrm{comp}}^2 + N_{\mathrm{comp}} d)\bigr)$** |

> **Why Scaling Stalls:** The derived $\mathcal{O}(d^7)$ FFN tangent-Hessian LS cost, $\mathcal{O}(H_{\mathrm{tot}} d^6)$ `solve_Mu` solve, and non-convex $2 H_{\mathrm{tot}}$-variable VarPro scans directly explain the empirical bottlenecks observed beyond `d=16` and `H_tot >= 6`.

## 4. Experimental Results & Explicit Failure Boundaries

Verified configurations (`seed=0`, acceptance criteria: max param `<= 1e-5`, max output `<= 1e-4` across 12 grids of scales `{0.01, 0.1, 1, 10}` × lengths `{1, 5, 32}`, `100` random tests each):

| Configuration (`L, d, H/layer, d_ff/layer`) | Status | `G0` Oracle Err | `G1` Rel. Resid | Max Aligned Param Err | Max Output Err (1,200 tests) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`L=1, d=16, H=4, d_ff=8`** (`seed=0`) | **PASS** | `9.758e-11` | `5.386e-8` | **`2.088e-7`** (`L0_attn_const`) | **`5.462e-7`** (`scale=0.01, T=32`) |
| **`L=2, d=16, H=2, d_ff=4`** (`seed=0`) | **PASS** | `1.675e-10` | `1.296e-8` | **`7.246e-7`** (`L1_ffn_const`) | **`1.074e-6`** (`scale=0.1, T=32`) |
| `L=3, d=16, m=12` | **FAIL** | — | — | High-rank FFN joint-diag anchor failures (attention checkpoint saved only) | No end-to-end pass |
| `L=2, d=20, m=8` | **FAIL** | — | — | Only `12` consistent FFN anchors survived vs. `42` required (`2(d_b+2)`) | Aborted explicitly |
| `H_tot >= 6` joint scan | **FAIL** | — | — | Ill-conditioned VarPro alias minima & high scan cost | No end-to-end pass |
| Any $m = L d_{\mathrm{ff}} > d - 2$ | **REJECTED** | — | — | Hard tangent-space rank wall ($m \le d_b - 1 = d-2$) | Rejected pre-query |

> **Scope Boundary:** Does **not** cover classic Post-LN BERT, discrete token APIs, attention masks, quantization, or real pretrained checkpoints.

## 5. Source Code Links

- Target model, scaling fit & VarPro beam fitter: [`code/preln_continuous_extraction/bert_core.py`](../code/preln_continuous_extraction/bert_core.py) — `PreLNBert` (L25), `scaling_fit` (L91), `scan_data` (L143), `varpro_polish_fast` (L173), `scan_fit_beam` (L184)
- Centered hypersphere oracle & equivalent model: [`code/preln_continuous_extraction/e2e.py`](../code/preln_continuous_extraction/e2e.py) — `make_basis` (L12), `Oracle` (L16), `recover_G0_components` (L70), `EquivModel` (L101), `effective_truth` (L142)
- Attention VarPro consensus & `solve_Mu`: [`code/preln_continuous_extraction/attn_recover2.py`](../code/preln_continuous_extraction/attn_recover2.py) — `fit_scan` (L8), `fit_group` (L33), `recover_attention` (L134), `solve_Mu` (L203)
- FFN spherical Hessian & joint diagonalization: [`code/preln_continuous_extraction/ffn_recover2.py`](../code/preln_continuous_extraction/ffn_recover2.py) — `anchor_data` (L17), `joint_diag` (L66), `refine_joint_diag` (L105), `fit_neuron_curve` (L135), `recover_ffn2` (L162), `resolve_signs_and_c0` (L285)
- Sublayer ordering, assembly & CLI driver: [`code/preln_continuous_extraction/order_recover.py`](../code/preln_continuous_extraction/order_recover.py) — `build_G1_design` (L12), `recover_order` (L54), `group_sublayers` (L79); [`code/preln_continuous_extraction/assemble.py`](../code/preln_continuous_extraction/assemble.py) — `assemble_multi` (L7), `align_multi` (L30); [`code/preln_continuous_extraction/run_generic.py`](../code/preln_continuous_extraction/run_generic.py) — `main` (L38)
