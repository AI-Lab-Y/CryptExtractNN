# LP01: Native FP32 End-to-End Backbone Extraction of Real Pretrained Pythia-14M (Strict L3)

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| **Real** `EleutherAI/pythia-14m` (`6L, d=128, H=24, r=32, m=3,072`; `1,189,632` raw / `1,179,067` canonical backbone) | **Scenario 3 · Continuous Input + Pre-Final-LN Residual**<br>Online **Native `FP32`** / Offline `FP64` | **Strict `L3`** — Complete canonical 6-layer backbone (zero ground-truth leakage) | `24/24` heads + `3,072/3,072` (100%) FFN; $L_\infty$ `M_OV ≤ 9.97e-5`, `W/A ≤ 9.94e-3`; `n=1024 ≤ 6.88e-4`; `RealTok Top-1 99.55%` | Track `1B_Pythia` Phase 4 (`iter_08`), 66-page LNCS Paper |

## 1. Abstract

Prior deep Transformer extraction work (`D01` / `D02`) operated only in `float64` on randomly initialized synthetic models and explicitly left real pretrained checkpoints open. Under **strict online native IEEE-754 `FP32` (23-bit mantissa, zero silent upcasting)**, this attack recovers the complete 6-layer pre-Final-LN backbone (`1,189,632` raw / `1,179,067` canonical parameters) of **unmodified official `EleutherAI/pythia-14m`** end-to-end across two disjoint black-box attack seeds (`S1` and unbroken from-scratch `S2`). Both seeds recover **100% of discrete structure** (`24/24` attention heads, `3,072/3,072` exact-GELU FFN neurons, `100%` signs, exact 6-layer assignment, and all `35/35` real anti-parallel near-cancelling FFN pairs) and achieve strict signed zero-flip $L_\infty$ errors down to `M_OV ≤ 9.97e-5` and `W/A ≤ 9.94e-3`. By combining $\psi$-decoupled spherical $G_0$ FFN extraction, discrete layer-swap search, fine-grained Gauss–Newton preconditioning, zero-cliff high-scale locking, Nyström-PCG refinement, and purely synthetic $C^\infty$ Cauchy low-scale polishing (`P-60`–`P-66`), the attack breaks the real-embedding cascade barrier (`B1-12`), reaching `6.77e-4–6.88e-4` on unseen `n=1024` sequences and `99.18%–99.55%` Top-1 (`100%` Top-5) on real token embeddings.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 3 (Online Native FP32)"]
        X(["Continuous Sequences X_0 in R^(B×n×128), quantized to fp32"])
        K("Known: 6L, d=128, H=24, r=32, Partial RoPE 25%, GELU, eps=1e-5")
    end

    subgraph MODEL["2. Target Real Pretrained EleutherAI/pythia-14m (CPU fp32, HF diff = 0.0)"]
        ATTN["TARGET · 24 Parallel Pre-LN Attn Heads (M_OV, 4-freq RoPE, b_q/k/v/o)"]
        FFN["TARGET · 3,072 Exact-GELU FFN Neurons (W, A, b; 35 anti-parallel pairs)"]
        ORD["TARGET · 6-Layer Parallel Assignment & Cumulative Biases (1,179,067 canonical)"]
        SLOW["BARRIER B1-17 · Ultra-Slow RoPE theta_3 = 0.001 (cancels >5,700x operationally)"]
    end

    subgraph REC["3. Four-Stage Native-FP32 Cryptanalytic Pipeline (Offline FP64)"]
        OUT(["Returned Pre-Final-LN Residual X_6 in fp32"])
        S1("1. Multi-Copy Lag-1..1344 Attention & Slow-Freq Penalty (P-52, P-66)")
        S2("2. Streaming 128d FFN + psi-Decoupled LM-GNCG Anti-Parallel Rescue (P-60)")
        S3("3. Streaming GH-LSQR Ordering + 3-Round Discrete Layer Swap (P-54, P-61)")
        S4("4. GN-S + Zero-Cliff + Nystrom-PCG + Synthetic Cauchy Polish (P-62..P-65)")
    end

    X --> ATTN --> FFN --> ORD --> OUT --> S1
    S1 --> S2 --> S3 --> S4
    ATTN -. "Finite-horizon near-unidentifiability" .-> SLOW
    K -. "Defines architecture & canonical gauge" .-> S4

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class X,K,S1,S2,S3,S4 known
    class ATTN,FFN,ORD target
    class OUT obs
    class SLOW barrier
```

> **Legend:** **Blue** = Continuous `float32` oracle queries, public architecture priors, and 4-stage offline `FP64` solver · **Red** = Real pretrained `Pythia-14M` canonical backbone parameters · **Amber** = Returned native `float32` pre-Final-LN residual state · **Pink (dashed)** = Ultra-slow RoPE finite-horizon boundary (`B1-17`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

`EleutherAI/pythia-14m` uses parallel residual blocks $X_\ell = X_{\ell-1} + A_\ell(\mathrm{LN}_{\ell,A}(X_{\ell-1})) + F_\ell(\mathrm{LN}_{\ell,F}(X_{\ell-1}))$, 4-frequency `rotate_half` Partial RoPE $\Theta = (1.0, 0.1, 0.01, 0.001)$ with 24 static dimensions, and exact GELU. Real pretrained weights exhibit severe pathologies absent from synthetic models: `55.8×` heavy-tailed FFN norms, sharp attention heads (`std_l` up to `9.98`), low-effective-rank head mixing (`r99 = 17 + 20`), `35` anti-parallel near-cancelling FFN pairs (such as `L3 #324/#357` with $\cos_w = +0.931, \cos_a = -0.970$), and a tiny real embedding scale (`row_rms = 0.0315`) that amplifies early-layer errors by `10×–33×` (`B1-12`).

To recover all `1,179,067` canonical parameters under 23-bit `FP32` rounding without touching real token embeddings:
- **Anti-parallel FFN rescue (`P-60`):** After streaming full-128d R1SP (`P-53`), direct $\psi$-decoupled spherical $G_0$ Gauss–Newton (`LM-GNCG`) with simultaneous `[1, Z]` affine refit, exact Schur leave-one-out rank-2 merge/respawn, and collinear dipole escape drops $G_0$ residual by `73.2×` and cleanly splits every anti-parallel pair.
- **Discrete layer-swap closure (`P-61`):** Continuous optimizers cannot jump across LayerNorm boundaries. A demeaned Gauss–Newton quadratic adjoint score alternates with bias refits for 3 rounds to fix tail `±1`-layer swaps (`3,069 → 3,072 = 100%`).
- **Staged curvature-balanced refinement (`P-62`–`P-65`):** Row-wise `14,011`-group `GN-S` preconditioning handles `~500×` weight skew; **Zero-Cliff High-Scale Locking** avoids `11.3×` low-scale softmax curvature cliffs before entering low-scale refinement; deep-history `QKc` unmixing + probe-sketched **Nyström-PCG** locks second-order accuracy; and purely synthetic `391K`-token $C^\infty$ per-token **Cauchy-L-BFGS** suppresses low-scale outlier gradients while protecting `n=1024`.

### Algorithmic Workflow

1. **Stage 1 — Multi-Copy Attention Extraction (`P-46`, `P-52`, `P-66`):** Extract all 24 signed `M_OV` matrices via multi-lag Richardson LR-OV + `SVT-AP` unmixing, refine full-dim lag-1 `M_OV` (`4.86×` gain), and separate all 4 RoPE frequencies using multi-copy prefixes `[x]^{K_x}[y]^{K_y}` up to lag `1,343` with Frobenius `C_3` ghost suppression (`12.9×` reduction).
2. **Stage 2 — Full-128d FFN & Anti-Parallel Closure (`P-47`, `P-53`, `P-60`):** Run streaming orthogonal subspace lifting (`78d` / `101d`), zero-query sample-mean `GELU'` sign locking, and GPU $\psi$-decoupled `LM-GNCG` with four-part noise hardening to reach `3,072/3,072` recall and `100%` signs.
3. **Stage 3 — Parallel Ordering & Discrete Swap (`P-54`, `P-61`):** Solve the matrix-free `151,080`-unknown `GH`-preconditioned LSQR ordering system, then run 3 rounds of demeaned GN discrete layer-swap search to achieve exact `[512×6]` assignment.
4. **Stage 4 — Multi-Scale Second-Order & Cauchy Polishing (`P-62`–`P-65`):** Run high-scale zero-cliff locking, deep-history `QKc` unmixing (`n=2..1024`), Nyström-PCG full-parameter locking, and purely synthetic low-scale Cauchy-L-BFGS polishing.

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Attack Seed `S1 (Preset 1)` | Attack Seed `S2 (Preset 2, From Scratch)` |
| :--- | :---: | :---: |
| **Oracle Implementation & HF Parity** | CPU `np.float32` (`shared_tools` audited), HF `max_abs_diff = 0.0` | Identical frozen code & audited CPU `np.float32` oracle |
| **Total Oracle Queries / Tokens Queried** | `2,129,478` queries / `6,231,542` tokens | `2,128,544` queries / `6,208,414` tokens |
| **Wall Time / Peak RAM (Offline RTX 4090)** | `15,726.7 s` (`4.37 hr`) / `2,986.2 MiB` | `15,967.6 s` (`4.44 hr`) / `3,086.2 MiB` |
| **Live Online `np.float32` Assertions** | `1,487,126` (`0` errors) | `1,483,136` (`0` errors; `3,394,893` total incl. ablations) |
| **Compliance & Leakage Checks** | `11/11` AST `0` violations, `17/17` traps, `32-bit BLAS`, `erff ≤ 1 ULP`, zero leakage | Same (`18/18` local/remote SHA-256 byte match) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

All parameter errors below use the **strict signed zero-flip elementwise max absolute error $\max_k|\hat{\theta}_k - \theta_k|$ ($L_\infty$)** after exact canonical gauge alignment (verifier self-check: `GT vs GT = 2.82e-18`, full gauge invariance `9.25e-14`, single-neuron sign flip triggers `0.3403`):

| Metric Category (Strict $L_\infty$ / Functional) | Attack Seed `S1 (Preset 1)` | Attack Seed `S2 (Preset 2)` | Independent Verifier Check |
| :--- | :---: | :---: | :---: |
| **Discrete Structure (`Heads / FFN / Signs / Anti-Parallel`)** | `24/24` / `3,072/3,072` / `100%` / `35/35` | `24/24` / `3,072/3,072` / `100%` / `35/35` | Exact `[512×6]` both seeds |
| **Tier I Core $L_\infty$ (`M_OV / W_eff / A_eff / b_eff / c_p / c_mean`)** | `9.97e-5` / `6.76e-3` / `5.20e-3` / `2.87e-2` / `1.22e-2` / `7.25e-5` | `9.74e-5` / `9.94e-3` / `8.31e-3` / `3.63e-2` / `1.05e-2` / `4.05e-5` | Zero post-hoc sign flips |
| **Tier II Operational Lags $L_\infty$ (`M_0 / M_1 / bk_1 / M_200 / bk_200`)** | `7.74e-4` / `7.93e-4` / `1.60e-3` / `3.20e-2` / `1.11e-1` | `9.34e-4` / `8.68e-4` / `5.76e-4` / `2.60e-2` / `6.43e-2` | Tight across operational lags |
| **Tier III Ultra-Slow RoPE (`bk_C3`, $\theta_3=0.001$)** | `9.223` (cancels `5,758×` in `bk_1`) | `3.796` (cancels `6,593×` in `bk_1`) | Explained by Theorem 2 (`LP04`) |
| **Unseen Continuous (`n16 / n512 / n1024(B16) / sv002`)** | `3.02–3.22e-4` / `4.63–4.83e-4` / **`6.77e-4`** / `2.24–7.64e-3` | `3.74–4.02e-4` / `4.92–5.16e-4` / **`6.88e-4`** / `2.74–3.24e-3` | `16/16` unseen splits `PASS` |
| **Post-Hoc `RealTok` (`n=1..256` & `n=512` 2,304-tok Top-1 / Top-5)** | **`99.55%`** / `99.18%` / **`100%`** | **`99.41%`** / `99.35%` / **`100%`** | Breaks `B1-12` with zero embedding leakage |
| **Controlled Ablations (`Suite D1–D5`)** | `5/5 PASS`: `D1` `12.9×` `C_3` & `4.86×` OV; `D2` `73.2×` $G_0$; `D3` `3,069→3,072`; `D4` Cauchy `+18.3%`; `D5` algebraic init beats random by **`2,512×–3,013×`** | Verified across both seeds | Confirmed by verifier |

> **Scope & Honest Boundaries:** Uses the idealized Scenario 3 continuous pre-Final-LN residual interface (untied `embed_in` and `embed_out` are outside this interface; see `LP05` for the 50k-logit interface). The ultra-slow RoPE basis-split entry `bk_C3` (`3.80–9.22`) reflects a fundamental finite-horizon near-unidentifiability limit (`B1-17`, proved in `LP04`) rather than an algorithmic bug, and cancels by `>5,700×` in operational attention scores.

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** (Round 2 & Round 3 dual-seed strict $L_\infty$) by independent `crypto-verifier` (`3eceb384-5238-4d68-b725-7420537188f3`), including 5 fresh unseen evaluation seeds, `B=16 n=1024`, and `n=512` 2,304-token `RealTok` verification.
- **Registered Primitives & Barriers:** Primitives **`P-60`–`P-66`**; breaks barrier **`B1-12`** under pre-Final-LN access.
- **Bundled Source Code (`code/`):** [`code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/`](../code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/) ([`target_real_pythia14m_prefln_fp32.py`](../code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/target_real_pythia14m_prefln_fp32.py), [`run_iter08_prefln_l3.py`](../code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/run_iter08_prefln_l3.py), [`eval_preset_linf_posthoc.py`](../code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/eval_preset_linf_posthoc.py), [`test_iter08_audit.py`](../code/tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/test_iter08_audit.py)) · [`shared_tools/`](../code/shared_tools/) · [`MANIFEST.json`](../code/tracks/1B_Pythia/weights_cache/pythia-14m/MANIFEST.json)
- **Local Workspace Artifacts:**
  - Track report: `tracks/1B_Pythia/FINAL_REPORT_PHASE4.md`
  - Frozen package & derivation: `tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/DERIVATION_AND_REPORT.md`
  - Verifier review: `tracks/1B_Pythia/iter_08_real_pythia14m_prefln_l3/verifier_round3_dual_seed_linf_ACCEPT.md`
  - Full 66-page Springer LNCS paper: `tracks/1B_Pythia/paper_lncs/main.pdf`
  - Saved recovered checkpoints (`.npz`, `18.87 MB` each): `ckpt_preset1/stage4_final.npz` (SHA-256 `44f279fd1029bf15`) and `ckpt_preset2/stage4_final.npz` (SHA-256 `41ccaa7698724a4d`).
