# S12: Gemma 4 E-Style Uniform 4-Bit Quantized Embedding Snapping Diagnostic

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A05](../architectures/A05_gemma4E_quantized.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 4 E-style (`2/32, V=128`, synthetic int4) | **Regime I** (subspace) + **Conditional Oracle Diag.** (snapping) | Class A | 2-dec max pre-round error `8.22e-4 << Delta/2`; `100%` oracle match; blind snapping blocked | Sec. 4.4, Sec. 5.3 |

## 1. Abstract

Motivated by Gemma 4 E-style int4 quantization-aware training (QAT), this scenario asks whether discrete weight lattices amplify continuous subspace extraction into **exact zero-error entrywise recovery**. On a `128 × 32` synthetically quantized uniform 4-bit tied embedding prototype ($\Delta \approx 0.129$, uncapped), Stage 1 (**pure discrete black-box Regime I**) recovers the uncentered column space $\mathrm{col}(\mathbf{E})$ from 2–5 decimal absolute raw logits. Stage 2 (**conditional truth-assisted diagnostic**, strictly non-black-box) aligns the unknown basis $\mathbf{G}$ and grid spacing $\Delta$ with ground-truth weights before nearest-grid rounding. Even at 2-decimal precision, maximum pre-rounding error is `8.22e-4 << Delta/2 ≈ 0.064`, achieving `100%` exact entrywise recovery under oracle alignment — proving observation noise alone is not protective, while unknown basis rotation ($\mathbf{G}\in GL(d)$ or residual $\mathbf{Q}\in O(d)$) remains the open barrier against blind snapping.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes x (n >= d)"])
    end
    subgraph MODEL["2. Gemma 4 E Quantized Prototype"]
        BODY["2-Layer Uncapped Decoder"]
        HEAD["TARGET · 4-Bit Grid E (Delta ~ 0.129)"]
    end
    subgraph REC["3. Blind Stage vs. Oracle Diagnostic"]
        OUT(["2-5 Decimal Absolute Raw Logits"])
        SVD("Black-Box SVD: W_hat = E·G")
        BAR["BARRIER · Rotation Off Grid Axes"]
        DIAG["ORACLE DIAG · Error 8.2e-4 -> 100%"]
    end
    X --> BODY --> HEAD --> OUT --> SVD
    SVD --> BAR
    SVD -. "Truth-assisted only" .-> DIAG
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,SVD known
    class HEAD target
    class OUT obs
    class DIAG cond
    class BAR neg
    class BODY internal
```

> **Legend:** **Blue** = Black-box query & SVD stage · **Red** = Uniform 4-bit quantized matrix $\mathbf{E}$ · **Pink dashed** = Blind coordinate-rotation barrier · **Purple** = Non-black-box oracle diagnostic.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Lattice Margin vs. Coordinate-Frame Rotation Barrier)

If every weight entry lies on a uniform lattice $w_{ij} \in \Delta\mathbb{Z}$ ($\Delta > 0$), then in the **true coordinate frame**, satisfying:

$$\max_{i,j} \bigl|\widehat{w}_{ij} - w_{ij}\bigr| < \frac{\Delta}{2}$$

guarantees zero-error entrywise snapping via $\mathrm{round}(\widehat{w}_{ij}/\Delta)\cdot\Delta$. However, blind transcripts yield only $\widehat{\mathbf{W}} = \mathbf{E}\mathbf{G}$ ($\mathbf{G}\in GL(d)$ unknown); even after Final-RMSNorm gauge fixing ([S02](S02_gemma1_rmsnorm_gauge_fixing.md)) under equal gains, an unknown orthogonal rotation $\mathbf{Q}\in O(d)$ remains, rotating integer lattice entries off the coordinate grid and blocking direct entrywise rounding without blind lattice/dictionary alignment.

### Diagnostic Workflow

1. **Synthetic 4-Bit Quantization**: Round a random `128 × 32` tied embedding matrix onto a uniform 4-bit grid ($\Delta \approx 0.129$, no QAT training loop).
2. **Black-Box Uncentered SVD**: Query $n \ge d$ prefixes for 2–5 decimal rounded absolute raw logits and extract $\widehat{\mathbf{W}}\in\mathbb{R}^{V\times d}$.
3. **Conditional Oracle Alignment & Snapping (Diagnostic)**: Solve $\mathbf{A}^\star = \arg\min_{\mathbf{A}}\|\widehat{\mathbf{W}}\mathbf{A}-\mathbf{E}\|_F$ using ground-truth $\mathbf{E}$, measure maximum entrywise pre-rounding error against $\Delta/2$, and snap to $\Delta\mathbb{Z}$.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ | Absolute raw-logit queries |
| **Client Time** | $\mathcal{O}(Vn\mu + Vd^2)$ | SVD $\mathcal{O}(Vn\mu)$ + diagnostic alignment $\mathcal{O}(Vd^2)$ + rounding $\mathcal{O}(Vd)$ |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores raw score matrix |

## 4. Experimental Results

GeGLU Gemma 4 E-style synthetic uniform 4-bit prototype (`L=2, d=32, V=128`, $\Delta \approx 0.129$, $\Delta/2 \approx 0.064$):

| Output Precision | Max Pre-Rounding Error (Oracle-Aligned) | Margin vs. $\Delta/2 \approx 0.064$ | Exact Post-Rounding Match | Trust Classification |
| :---: | :---: | :---: | :---: | :--- |
| **2 decimals** | `8.22e-4` | `~78×` below half-step | **100%** | Conditional truth-assisted diagnostic |
| **3–5 decimals** | `<< 8.22e-4` | Far below half-step | **100%** | Conditional truth-assisted diagnostic |
| **Blind (no oracle)** | Rotated off axes by unknown $\mathbf{G}$ / $\mathbf{Q}$ | Cannot snap directly | **Not achieved (open)** | Operational Boundary 3 (Sec. 5.3) |

> **Security Takeaway:** Output rounding noise as coarse as 2 decimal places is already far below the 4-bit quantization step; the barrier preventing blind entrywise extraction is strictly the unknown high-dimensional coordinate frame.

## 5. Source Code Links

- Primary GeGLU 4-bit diagnostic script: [`code/prototype_family_geglu/exp05_gemma4E_qat.py`](../code/prototype_family_geglu/exp05_gemma4E_qat.py)
- Matched SiLU control: [`code/prototype_family_silu_control/exp05_gemma4E_qat.py`](../code/prototype_family_silu_control/exp05_gemma4E_qat.py)
- Prototype model & SVD utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `Transformer` (L42), `svd_attack` (L155)
