# LP05: Partial Parameter Recovery of Real Pretrained Pythia-14M (50k Logits, ≤4 GiB RAM) in Native FP32

[← Scenario Index](../01_attack_scenarios_index.md) · [Catalog Home](../README.md) · [Source Code](../code/README.md)

| Target Model | Access Regime & Precision | Recovery Scope | Headline Metric | Accompanying Source |
| :--- | :--- | :--- | :--- | :--- |
| `EleutherAI/pythia-14m` (`6L, d=128, V=50,304`; `7,628,800` visible / `7,614,138` canonical continuous params) | **Scenario 2 · Continuous Input + Official 50,304-Dim Raw Logits**<br>Online **Native `FP32`** / Offline Pure-NumPy `FP64` | **Partial Parameter Recovery** (not full parameter recovery; misses `~1–2%` FFN, `~4%` layer swaps, real-token scale, and untied `embed_in`) | `A_out 7.96–8.03e-8`; `24/24` heads (`100%` 6-layer order); `98.1–99.0%` full-127d FFN; standard-scale 50k logits `1.74–5.33%` | [`code/experiments/pythia/pythia14m_real_fp32_logits/`](../code/experiments/pythia/pythia14m_real_fp32_logits/) |

## 1. Abstract

Operating under a **weaker Scenario 2 interface** (observing only official 50,304-dim raw vocabulary logits after Final LayerNorm and `embed_out`) and a **strict laptop hardware envelope (`≤ 2 CPU cores`, `Peak RSS ≤ 4.0 GiB`, pure NumPy with zero SciPy)**, this attack performs **partial parameter recovery** of unmodified official `EleutherAI/pythia-14m` under **online native IEEE-754 `FP32`**. Across two independent attack seeds (`58.8–72.2 min`, `2.22–2.82 GiB` RAM, `9.44M` total live `float32` assertions), the pipeline recovers the `6.44M`-parameter outer LM head to `7.96–8.03e-8`, all `24/24` signed attention heads with `100%` exact 6-layer assignment, and `98.08%–98.99%` of all `3,072` real FFN neurons in full 127 centered dimensions (`100%` `A`-signs, `95.5%–96.3%` layer order). Using multi-copy prefixes, it **overcomes the slow-RoPE causal dilution barrier** and reaches **`1.74%–5.33%` relative error** (`99.6%–100%` Top-5) on unseen standard-scale `n=1..256` 50,304-dim raw logits. Because `~1%–2%` of weak/anti-parallel FFN neurons remain unrecovered, `~4%` of FFN neurons retain `±1`-layer swaps, untied `embed_in` is outside the continuous interface, and tiny real-token embedding scales (`row_rms = 0.0315`) trigger `10×–33×` LayerNorm cascade amplification (`64%–86%` error), this result is strictly **partial parameter recovery** rather than full parameter recovery (full backbone recovery on `EleutherAI/pythia-14m` is achieved under Scenario 3 in `LP01`).

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Scenario 2 (Local <=2 CPU Cores, <=4 GiB RAM)"]
        X(["Continuous Sequences X_0 in R^(B×n×128), quantized to fp32"])
        K("Known: Official Pythia-14M Topology (6L, d=128, V=50,304, Final LN)")
    end

    subgraph MODEL["2. Target Real Pretrained EleutherAI/pythia-14m (50,304-Dim Raw Logits)"]
        BACK["TARGET · 6L Centered Backbone (24 Heads, 3,072 GELU FFN, 1.175M canonical)"]
        OUTHEAD["TARGET · Fused Final LN + embed_out (A_out 50304x127 + b_eff, 6.439M)"]
        UNSEEN["GRAY · Untied embed_in (6.439M, structurally outside continuous interface)"]
        CASC["LIMIT · Real Embedding row_rms=0.0315 -> 10x–33x Low-Scale Cascade Floor"]
    end

    subgraph REC["3. Low-Memory Pure-NumPy Pipeline (Offline FP64, Zero SciPy)"]
        OUT(["Returned 50,304-Dim Raw Logits in Native fp32"])
        S0("0. Outer Head SVD & Centered Gauge Mapping (A_out <= 8.0e-8)")
        S1("1. Multi-Lag SVT-AP + Multi-Copy Prefix [x]^Kx [y]^Ky (Slow-RoPE Rescue)")
        S2("2. Streaming 78d/101d Subspace Lifting + Pass-2 Deflation (99.0% FFN)")
        S3("3. Matrix-Free <600 MB GH-LSQR Ordering + Reduced-QR Low-Mem Polishing")
    end

    X --> BACK --> OUTHEAD --> OUT --> S0 --> S1 --> S2 --> S3
    BACK -. "Amplifies residual errors on tiny real-token scale" .-> CASC
    UNSEEN -. "Never queried by continuous X_0" .-> X

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef barrier fill:#fff0f6,stroke:#eb2f96,stroke-width:2px,stroke-dasharray:5 5,color:#9e1068
    classDef gray fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#595959
    class X,K,S0,S1,S2,S3 known
    class BACK,OUTHEAD target
    class OUT obs
    class CASC barrier
    class UNSEEN gray
```

> **Legend:** **Blue** = Continuous `float32` probes and low-memory pure-NumPy solver · **Red** = Visible `7.61M` canonical parameters (`A_out + b_eff` + 6-layer centered backbone) · **Amber** = Returned 50,304-dim raw `float32` logits · **Pink (dashed)** = Real-embedding low-scale cascade barrier · **Gray** = Untied `embed_in` outside Scenario 2 continuous access.

## 3. Core Idea, Workflow, and Resource Profile

### Mathematical Principle

Real pretrained `EleutherAI/pythia-14m` breaks standard synthetic extraction pipelines through six real-weight pathologies: sharp softmax heads (`std_l` up to `9.98`), static and slow-frequency heads (`L3H1`, `L3H3`), low-effective-rank head mixing (`L2H1 r99=20` + `L2H2 r99=17`), `55.8×` heavy-tailed FFN norms, causal $1/(1+\Delta)$ dilution of the slowest RoPE frequency $\theta_3 = 0.001$, and a `16.4 GB` dense ordering tensor. Six native-`FP32` methods solve these within `≤ 4 GiB` RAM:
- **Multi-lag Richardson LR-OV + nuclear-norm `SVT-AP`:** Lifts the head spectral gap from `1.02×` to `7.89–11.48×` and cleanly splits mixed low-rank heads `L2H1` / `L2H2` (`0/3 → 3/3` seeds).
- **Multi-copy prefix amplification:** Querying `[x]^{K_x}[y]^{K_y}` (`K_x = 192, n = 1,344`) boosts prefix attention mass by `192×` (usable fraction `2.8% → 22.3%`), jumping `S_2` from `+0.018` to `+0.813/+0.871`, `S_3` max to `+0.980`, and `bk_50` from `+0.053` to `+0.969/+0.981`.
- **Streaming orthogonal subspace lifting & `< 600 MB` streaming `GH`-LSQR ordering:** Breaks the $d_c = 26$ quadratic collinearity wall (`A_S` error drops `31.5×` using `< 100 MB` scratch) and replaces the `16.4 GB` dense ordering tensor with on-the-fly per-head `DGEMM` + 12-probe Girard–Hutchinson column preconditioning (`6.21×` lower residual, `3.0×` fewer layer errors), plus reduced-QR `A_out` compression (`< 35 MB`) for joint polishing.

### Algorithmic Workflow

1. **Stage 0 — Outer Readout (`6.44M`):** Extract centered readout $A_{\text{out}} = W_{\text{out}}\operatorname{diag}(\gamma_f)U \in \mathbb{R}^{50304 \times 127}$ and $b_{\text{eff}} = W_{\text{out}}\beta_f$ (`7.96–8.03e-8`).
2. **Stage 1 — Attention & Multi-Copy RoPE:** Recover all `24` signed `M_OV`, tight-chord `M_1` (`L5H3` usability `10.8% → 99.6%`), and long-lag multi-copy `rotate_half` factors.
3. **Stage 2 — Streaming Full-127d FFN:** Run preallocated full-$Q_{3073}$ R1SP (`t=0.02`, `13.64×` denoising), zero-query sample-mean `GELU'` sign lock, `78d/101d` orthogonal lifting, and clean-gated Pass-2 deflation (`+149/+290` weak neurons).
4. **Stages 3–4 — Low-Memory Ordering & Reduced-QR Polishing:** Assign heads (`24/24`) and FFN (`95.5%–96.3%`) within `< 600 MB`, then run reduced-QR `FFN → Joint` polishing (`34,376` tokens, `< 2.82 GiB` peak RAM).

### Query, Compute, and Audit Profile

| Resource / Audit Metric | Attack Seed 1 | Attack Seed 2 |
| :--- | :---: | :---: |
| **Hardware Cap & Measured Peak RSS** | `≤ 2` CPU cores / **`2.82 GiB`** (`2,886.5 MiB`) | `≤ 2` CPU cores / **`2.22 GiB`** (`2,276.3 MiB`) |
| **Recovery Queries / Tokens / Wall Time** | `1,208,326` queries / `2,679,978` tokens / `72.2 min` | `1,207,366` queries / `2,576,618` tokens / `58.8 min` |
| **Live Online `np.float32` Assertions** | `2,136,024` (`0` errors; `9,444,924` across all runs) | `2,036,711` (`0` errors) |
| **HF Parity & Compliance** | Official `HF diff = 0.0`, pure NumPy `FP64`, zero SciPy, zero leakage | Same (`3` unseen blind evaluation seeds passed) |

## 4. Experimental Results, Ablations, and Explicit Boundaries

| Evaluation Metric (`EleutherAI/pythia-14m`, 50,304-Dim Raw Logits) | Single-Copy Baseline | Multi-Copy Seed 1 | Multi-Copy Seed 2 |
| :--- | :---: | :---: | :---: |
| **Outer Readout `A_out (6.44M)` Rel. Error** | `7.95–7.96e-8` | **`7.96e-8`** | **`8.03e-8`** |
| **Signed `M_OV` (`24/24` Heads) / 6-Layer Head Order** | `2.71–2.91%` / `21–22/24` | `2.50%` / **`24/24 (100%)`** | `2.64%` / **`24/24 (100%)`** |
| **Slow RoPE (`S_2 / S_3 max / bk_50`) — Multi-Copy Rescue** | `S_3 = +0.011` (`0/24`) | **`+0.813` / `+0.974` / `+0.969`** | **`+0.871` / `+0.980` / `+0.981`** |
| **Full-127d FFN Recall (`u@0.90`) / Signs (`A / W`)** | `96.0%` (subspace) / `99.9%` | **`3,041/3,072 (98.99%)`** / `100% / 99.97%` | **`3,013/3,072 (98.08%)`** / `100% / 99.93%` |
| **FFN 6-Layer Order (`Exact / ≤±1` Layer)** | Not run | **`95.46%`** / `99.3%` | **`96.28%`** / `99.4%` |
| **Unseen Standard-Scale 50k Raw Logits (`n=1..256`, `sc=1.0`)** | Not run | **`1.74%–5.33%`** (`cos 0.9986–0.9999`, Top-5 `99.6–100%`) | Verified; 3 blind seeds **`1.58%–5.18%`** |
| **Controlled Ablations (`4/4` Pass)** | `4/4 PASS` | **`4/4 PASS`** (`2.8×` `M_50/200`; `31.5×` `A_S`; `6.21×` order; `11.3–25.6×` vs. random) | Confirmed |

> **Scope & Honest Boundaries (Partial Parameter Recovery, Not Full Parameter Recovery):** Untied input embeddings `embed_in` (`6.44M`, `45.77%` of total weights) are structurally outside continuous post-embedding access. Within the visible `7.63M`-parameter continuous interface, this `≤ 4 GiB` CPU attack achieves strong partial recovery (`A_out ~8e-8`, `24/24` heads, `98.1%–99.0%` FFN recall, `1.74%–5.33%` error on unseen standard-scale 50,304-dim logits), but misses `~1%–2%` of FFN neurons and leaves `~4%` tail `±1`-layer swaps. At tiny real-token embedding scales (`row_rms = 0.0315`, `4×–12×` smaller than Layer 0 updates) and `sc=0.02`, residual anti-parallel FFN pairs (such as Layer 3 `#357/#324`) and those tail layer swaps amplify by `10×–33×` through LayerNorm, leaving `64%–86%` error (later resolved for the full backbone under Scenario 3 in `LP01`).

## 5. Verification & Source Code Links

- **Independent Verification:** Passed independent AST/precision auditing, zero-leakage checks, 3 unseen blind evaluation seeds (`1.58%–5.18%` standard-scale 50k logits), and native `FP32` reconstructed-model forward checks (`≤ 2.78e-7`).
- **Bundled Source Code (`code/`):** [`code/experiments/pythia/pythia14m_real_fp32_logits/`](../code/experiments/pythia/pythia14m_real_fp32_logits/) ([`target_real_pythia14m_fp32.py`](../code/experiments/pythia/pythia14m_real_fp32_logits/target_real_pythia14m_fp32.py), [`run_pythia14m_logits_fp32.py`](../code/experiments/pythia/pythia14m_real_fp32_logits/run_pythia14m_logits_fp32.py), [`stage1_real_attention_multicopy_fp32.py`](../code/experiments/pythia/pythia14m_real_fp32_logits/stage1_real_attention_multicopy_fp32.py), [`test_compliance_audit.py`](../code/experiments/pythia/pythia14m_real_fp32_logits/test_compliance_audit.py)) · [`shared_tools/`](../code/shared_tools/) · [`MANIFEST.json`](../code/experiments/pythia/weights_cache/pythia-14m/MANIFEST.json).
