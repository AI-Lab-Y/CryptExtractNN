# LP04: Ultra-Slow RoPE Finite-Horizon Near-Unidentifiability Theorem & Two-Axis Pretraining Law

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope (Evidence Grade) | Headline Metric | Track / Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| `EleutherAI/pythia-14m` + **3 `Pythia style` Controls** (`Rand-MatchedRMS`, `Rand-FastRoPE`, `Rand-StdInit`, `1.18M` canonical) + **11 RoPE Architectures** | **Scenario 3 · Exact Theory + 4 Full Native-`FP32` E2E Controls**<br>Online **Native `FP32`** / Offline `FP64` | **Theory + Strict `L3` Controlled Study** (`P-72`, `B1-17`) | $\sigma_{\min}=\frac{\Phi^2}{12\sqrt{10}}$, $\Omega(\Phi^{-2})$ minimax bound; Amplitude help **`121–149×`** vs. Iso-RMS 7D tax **`33–87×`** (Tier III `12k–36k×`) | Track `1B_Pythia` Phase 5 RQ2–RQ3 (`iter_09`), 66-page LNCS Paper §§7.2–7.3 |

## 1. Abstract

This study answers two general theoretical questions for low-precision Transformer cryptanalysis. First, **why do ultra-slow RoPE basis-split parameters (`N_stat`, `C_min`, `bk_C_min`) show large elementwise errors in finite-context extraction (`LP01`, `LP02`) while cancelling by orders of magnitude in operational attention scores?** **Theorem 2** proves exact asymptotic singular values ($\sigma_{\min}(\Psi_{\mathrm{unif}})=\frac{\Phi^2}{12\sqrt{10}}$, $\sigma_{\min}(\Psi_{bk})=\frac{\Phi^2}{8\sqrt{5}}$), exact Fisher–Cramér–Rao bounds, matching Le Cam two-point $\Omega(\Phi^{-2})$ minimax lower bounds, and exact $\ln$-free causal dilution laws ($\Theta(N)$ equal-noise / $\Theta(\sqrt{N})$ probability-normalized) whenever $\Phi = \theta_{\min}(N-1) \lesssim 1$, verified to `8–15` significant digits in 60-digit `decimal` across 11 architectures (`Pythia-14M/70M`, `Llama-3`, `Qwen2.5`, etc.). Because **Proposition 3** proves that silently deleting slow frequencies collapses `RealTok Top-1` from `100%` to `42.58%`, we establish the **Three-Tier $L_\infty$ Evaluation Taxonomy (`P-72`)**. Second, **are pretrained weights easier or harder to extract than random weights?** Four full native-`FP32` end-to-end runs on matched `Pythia-14M` architectures — including byte-identical `Corner B` / `Corner C` checkpoints differing only in `rotary_emb_base` (`10000` vs. `16`) and a `std=0.02` control rescued via 32-query blind calibration — prove the **Two-Axis Pretraining Law**: weight amplitude growth is a **`121×–149×` positive help**, whereas iso-RMS seven-dimensional structural specialization is a pure negative tax (**`33×–87×`** worse Tier I core $L_\infty$ and **`12,360×–36,277×`** Tier III amplification).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. EleutherAI/pythia-14m + 3 Pythia style Controls (Byte-Identical B & C)"]
        A["EleutherAI/pythia-14m (Corner A, base=10000)"]
        B["Pythia style Rand-MatchedRMS (Corner B, base=10000)"]
        C["Pythia style Rand-FastRoPE (Corner C, base=16, byte-identical to B)"]
        D["Pythia style Rand-StdInit (std=0.02 + 32q P-72 Calibration)"]
    end

    subgraph MODEL["2. Identical Native-FP32 End-to-End Pipeline & Exact Minimax Theory"]
        THM["BARRIER B1-17 · Theorem 2: Phi = theta_min(N-1) <= 1 -> Omega(Phi^-2) Lower Bound"]
        AX1["AXIS 1 · Weight Amplitude Growth (StdInit -> MatchedRMS): 121x–149x Help"]
        AX2["AXIS 2 · Iso-RMS 7D Specialization (MatchedRMS -> Real): 33x–87x Tier I Tax"]
    end

    subgraph REC["3. Three-Tier L_inf Taxonomy (P-72) & Universal Synthesis"]
        T1("Tier I: Non-Degenerate Core Blocks (M_OV, W_eff, A_eff, b_eff, c_p)")
        T2("Tier II: Operational Lag Quotient {M_Delta, bk_Delta} (cancels Theta(Phi^-2))")
        T3("Tier III: Slow-RoPE Basis Split + Cancellation Ratio (Arch 1.9–5.1x vs Real 12k–36kx)")
    end

    A --> AX2 --> T1
    B --> AX1 --> T1
    B --> AX2
    C --> THM --> T3
    D --> AX1
    THM --> T2

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    class A,B,C,D,T1,T2,T3 known
    class AX1,AX2 target
    class THM barrier
```

> **Legend:** **Blue** = Four matched-architecture `Pythia-14M` controls and Three-Tier $L_\infty$ reporting standard (`P-72`) · **Red** = Two competing physical axes of pretraining (amplitude vs. structural specialization) · **Pink (dashed)** = Theorem 2 ultra-slow RoPE minimax barrier (`B1-17`).

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

For any RoPE Transformer with smallest frequency $\theta_{\min}$ queried up to causal lag $\Delta \le N-1$, define the dimensionless horizon phase $\Phi := \theta_{\min}(N-1)$. When $\Phi \to 0^+$ and $N \gg 1$:
- **Exact singular values & near-gauge mode:** $\sigma_{\min}(\Psi_{\mathrm{unif}}) = \frac{\Phi^2}{12\sqrt{10}} + O(\Phi^4)$ and $\sigma_{\min}(\Psi_{bk}) = \frac{\Phi^2}{8\sqrt{5}} + O(\Phi^4)$. The smallest right singular vector aligns with $v_{\mathrm{gauge}} = \frac{1}{\sqrt{2}}(1, -1, 0)^\top$ ($\cos = 1 - \frac{\Phi^2}{16} + O(\Phi^4)$), corresponding to $(N_{\mathrm{stat}}+E, C_{\min}-E)$.
- **Exact Fisher–CRLB & Le Cam minimax lower bounds:** Under effective per-lag noise $\sigma_{\mathrm{eff}}$, any unbiased estimator obeys $\sqrt{\mathrm{Var}(\hat{N}_{\mathrm{stat}})}, \sqrt{\mathrm{Var}(\hat{C}_{\min})} \ge \frac{12\sqrt{5}\,\sigma_{\mathrm{eff}}}{\sqrt{N}\,\Phi^2}$, $\sqrt{\mathrm{Var}(\hat{S}_{\min})} \ge \frac{8\sqrt{3}\,\sigma_{\mathrm{eff}}}{\sqrt{N}\,\Phi}$, and $\sqrt{\mathrm{Var}(\hat{\beta}_{C,\min})} \ge \frac{8\sqrt{5}\,\sigma_{\mathrm{eff}}}{\sqrt{N}\,\Phi^2}$ with $\mathrm{Corr}(\hat{N}_{\mathrm{stat}}, \hat{C}_{\min}) = -1 + O(\Phi^4)$. Without unbiasedness assumptions, Le Cam's two-point method yields matching $\Omega(\Phi^{-2})$ minimax lower bounds, while the same worst-case perturbation cancels by $\Theta(\Phi^{-2})$ across all operational lags $\Delta \le N-1$.
- **Exact $\ln$-free causal dilution:** Under single-copy causal softmax weight $w_\Delta = (1+\Delta)^{-2}$, exact $2\times 2$ Schur-complement asymptotics prove that causal dilution adds a $\frac{N}{\sqrt{15}} = \Theta(N)$ penalty under equal-noise Fisher (`302.7×` on `Pythia-14M N=1024`; `8,481×` on `Qwen2.5 N=32768`) and $\frac{\pi}{\sqrt{90}}\sqrt{N} = \Theta(\sqrt{N})$ under probability-normalized weights (`12.13×`; `60.09×`), with **no $\ln N$ factor**. Multi-copy prefixes (`P-52`) remove causal dilution but cannot bypass the uniform-weight $\Omega(\Phi^{-2})$ ceiling.
- **32-query blind scale calibration (`P-72`):** Official `std=0.02` initialization suppresses `||G_0||_rms` to `0.081` (`790×` below unit carrier at $\eta=64$), causing unmodified Stage 1A to fail (`s24/s25 = 1.002×, 0/24`). A 32-query black-box probe triggers adaptive radius/step calibration whenever `||G_0||_rms < 0.25` plus an `ov_refit_delta > 0.15` guard, rescuing `Rand-StdInit` to `100%` structure and strict `L3`.

### Algorithmic Workflow

1. **60-Digit Theorem Verification & Horizon Sweep:** Verify closed-form singular values and CRLB across 11 real/synthetic RoPE architectures and sweep context horizon $N = 64 \to 2048$ on `L0H0` (`bk_C3` drops `4.27×10^6×`, `C_3` drops `6.51×10^6×`, while `M_1/bk_1` remain flat).
2. **Byte-Identical `Corner C → B → A` Decoupling:** Run the exact frozen `iter_08` native-`FP32` pipeline unmodified on `Corner C` (`rotary_emb_base=16`) and `Corner B` (`rotary_emb_base=10000`, byte-identical `model.safetensors`, SHA-256 `6e660241...`) to isolate pure architecture vs. pretrained interaction.
3. **Two-Axis End-to-End Controls:** Run `Rand-StdInit` (both unmodified failure and `P-72` 32-query blind-calibrated recovery) and compare all four matched `Pythia-14M` endpoints under the `P-72` Three-Tier $L_\infty$ standard.

### Query, Compute, and Audit Profile

| Audit Check | Verified Evidence |
| :--- | :--- |
| **Native `FP32` Compliance (All 4 Controls)** | `10` files AST `0` violations, `17/17` traps, 32-bit BLAS (`13,995/16,384`), `erff ≤ 1 ULP`, `zero_leakage = True`, **`4,953,389`** new live `np.float32` assertions (`0` errors) |
| **Byte-Identical B/C Provenance** | `Corner B` and `Corner C` share exact `56,279,423 B` `model.safetensors` (SHA-256 `6e660241...`); only `rotary_emb_base` changes (`10000` vs. `16`) |
| **60-Digit Theory Verification** | SVD-factored `rq2_rope_theory_verification.json` matches 60-digit `decimal` to `8–15` significant digits across 11 architectures |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Matched `Pythia-14M` Native-`FP32` E2E Metric (`eval_seed=99999`) | `Real Pythia-14M` (`P1 / P2`) | `Rand-MatchedRMS` (`B`, unmod.) | `Rand-FastRoPE` (`C`, unmod.) | `Rand-StdInit` (`P-72` blind) | Axis 1 (`Std/B`) | Axis 2 (`P1/B`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1A `s24/s25` / Stage 2A `s3072/noise`** | `7.54–8.24×` / `3.33–3.36×` | **`66.27×`** / **`7.80×`** | **`112.39×`** / **`7.80×`** | `13.94×` (unmod. `1.002×`) / `3.57×` | — | — |
| **Final Structure (`Heads / FFN u99 / Signs`)** | `24/24` / `3,072` / `100%` | `24/24` / `3,072` / `100%` | `24/24` / `3,072` / `100%` | `24/24` / `3,072` / `100%` | All exact | All exact |
| **Stage 4 Nyström $\lambda_1$ (`4.1b / 4.2b / 4.6c`)** | `1.6e3 / 4.9e4 / 7.6e3` | `3.3e2 / 2.2e3 / 7.9e2` | `3.0e2 / 2.2e3 / 7.4e2` | `5.1e1 / 4.0e3 / 1.1e3` | — | **`4.8×–22×`** |
| **Tier I `M_OV` Strict $L_\infty$** | `9.97e-5` / `9.74e-5` | **`1.15e-6`** | **`1.13e-6`** | `1.71e-4` | **`148.8×`** | **`86.6×`** |
| **Tier I Core Max $L_\infty$** | `2.87e-2` / `3.63e-2` (`b_eff`) | **`4.59e-4`** (`c_p`) | **`3.70e-4`** (`c_p`) | `5.53e-2` (`c_p`) | **`120.5×`** | **`62.6×`** |
| **Tier II Operational $\Delta \le 200$ Max $L_\infty$** | `1.11e-1` / `6.43e-2` | **`4.43e-4`** | **`3.45e-4`** | `6.44e-3` | `14.6×` | **`249.8×`** |
| **Tier III Slow-RoPE Max $L_\infty$ (`bk_C3/bk_1`)** | `9.223` (`5,758×`) / `3.796` (`6,593×`) | **`2.90e-4`** (`2.8×`) | **`1.46e-4`** (`1.8×`) | `2.86e-2` (`99.3×`) | **`98.6×`** | **`31,758×`** |
| **Unseen `n16_random` / `n1024_long` (`FP32`)** | `3.05–3.94e-4` / `7.44e-4` | **`1.21e-5`** / **`1.17e-5`** | **`1.19e-5`** / **`1.14e-5`** | `5.14e-4` / `4.63e-4` | `40–43×` | `25–64×` |
| **Unseen `RealTok` `n256` (`Top-1`)** | `2.62–3.72e-3` (`98–100%`) | **`4.50e-5`** (`100%`) | **`4.88e-5`** (`100%`) | `3.24e-3` (`98–100%`) | **`72–73×`** | **`58–78×`** |

- **Three-way decoupling (`Corner C → B → A`):** Pure architecture slow RoPE contributes only **`1.88×–5.07×`** (non-RoPE blocks strictly `1.00–1.03×`), while pretrained interaction multiplies Tier III error by **`12,360×–36,277×`**.
- **Proposition 3 (No silent dropping):** Deleting or freezing $\theta_3 = 0.001$ on real `Pythia-14M` degrades `n16_random` by `8,560× / 553×` and drops `n128 RealTok` Top-1 from `100.0%` to **`42.58% / 76.95%`**.

> **Scope & Honest Boundaries:** Full native-`FP32` end-to-end controls are run at 6-layer `Pythia-14M` scale (`1.18M` canonical parameters). Theorem 2 (`B1-17`) applies universally across all RoPE architectures with $\Phi_{\min}(N) \lesssim 1$ and is independently cross-confirmed on real 18.87M-parameter `Pythia-70M` (`LP02`).

## 5. Verification, Primitives, and Source Artifacts

- **Independent Audit:** Certified **`ACCEPT`** (Round 2) by independent `crypto-verifier` (`73c12019-5bc3-4321-a2ae-ebf8f6aad782`), including exact Schur-complement asymptotic verification and `547/547` zero-drift JSON checks.
- **Registered Primitives & Barriers:** Primitive **`P-72`** (Three-Tier $L_\infty$ Taxonomy + 32-query blind calibration); Barrier **`B1-17`** (Ultra-slow RoPE finite-horizon near-unidentifiability).
- **Bundled Source Code (`code/`):** [`code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/) ([`run_rq2_rope_theory_verify.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_rq2_rope_theory_verify.py), [`generate_random_pythia14m.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/generate_random_pythia14m.py), [`run_p5_random_e2e.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/run_p5_random_e2e.py), [`test_p5_audit.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/test_p5_audit.py), [`verify_p5_report_numbers.py`](../code/tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/verify_p5_report_numbers.py)) · [`shared_tools/`](../code/shared_tools/)
- **Local Workspace Artifacts:**
  - Track report: `tracks/1B_Pythia/FINAL_REPORT_PHASE5.md`
  - Full derivation & LNCS paper: `tracks/1B_Pythia/iter_09_phase5_lowprec_rope_weight_analysis/DERIVATION_AND_REPORT.md`, `tracks/1B_Pythia/paper_lncs/main.pdf` (§§7.2–7.3, Appendix A.4)
  - Saved control checkpoints (`.npz`, `18.87 MB` each): `ckpt_rand_matched_rms_p1/stage4_final.npz` (`78ddcc47...`), `ckpt_rand_fast_rope_p1/stage4_final.npz` (`56f15017...`), and `ckpt_rand_std_init_t1_p1/stage4_final.npz` (`cc7f1dd5...`).
