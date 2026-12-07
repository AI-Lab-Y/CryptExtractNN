# A05: Gemma 4 E (4-Bit Quantized) Architecture Family — Discrete Black-Box Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios S12 / S17](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Family Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Synthetic uniform 4-bit tied embedding grid ($\Delta\approx 0.129$), uncapped | Regime I (head) · Conditional Oracle Diag. · Grey-Box | Class A ($\mathrm{col}(\mathbf{E})$ blind; 100% snapping conditional only) · Class C | [S12](../scenarios/S12_gemma4E_4bit_quantized_snapping.md), [S17](../scenarios/S17_public_base_finetuning_shift.md) |

## 1. Abstract

The Gemma 4 E family uses low-bit (int4) quantization-aware training (QAT) to discretize weights onto uniform lattices $\Delta\mathbb{Z}$. On a reduced `2/32, V=128` synthetic uniform 4-bit prototype ($\Delta\approx 0.129$; [S12](../scenarios/S12_gemma4E_4bit_quantized_snapping.md)), the paper separates **observation noise** from **coordinate-frame ambiguity**: even 2-decimal rounded absolute raw logits hold maximum pre-rounding error to `8.22e-4 << Delta/2 ≈ 0.064`, enabling `100%` exact entrywise snapping once an oracle supplies the basis alignment $\mathbf{G}$ and step $\Delta$. Under purely blind transcripts, however, an unknown transform $\mathbf{G}\in GL(d)$ (or residual orthogonal rotation $\mathbf{Q}\in O(d)$ after RMSNorm gauge fixing) rotates integer entries off the coordinate grid, leaving blind lattice snapping an open problem.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Prefixes x (n >= d)"])
    end
    subgraph MODEL["2. Gemma 4 E Quantized Prototype"]
        BODY["2-Layer Uncapped Decoder"]
        HEAD["TARGET · Uniform 4-Bit Grid E"]
    end
    subgraph REC["3. Blind Stage, Barrier & Diagnostic"]
        OUT(["2-5 Decimal Absolute Raw Logits"])
        SVD("Black-Box SVD: W_hat = E·G / E·Q")
        BAR["BARRIER · Unknown Rotation Off Grid"]
        DIAG["ORACLE DIAG · 8.2e-4 -> 100% Snap"]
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

> **Legend:** **Blue** = Black-box uncentered SVD stage · **Red** = Uniform 4-bit tied grid $\mathbf{E}$ · **Pink dashed** = Coordinate-frame rotation barrier · **Purple** = Non-black-box oracle diagnostic.

## 3. Core Idea, Workflow, and Complexity

1. **Black-Box Uncentered Subspace (Regime I)**: Querying $n \ge d$ rounded absolute raw logits and taking thin SVD recovers $\mathrm{col}(\mathbf{E})$ modulo $GL(d)$ in $\mathcal{O}(Vn\mu)$ time and $\mathcal{O}(Vn)$ space (upgradable to $O(d)$ via [S02](../scenarios/S02_gemma1_rmsnorm_gauge_fixing.md), or combined with [S17](../scenarios/S17_public_base_finetuning_shift.md) for grey-box fine-tuning shifts).
2. **Oracle Lattice-Snapping Diagnostic & Blind Rotation Barrier ([S12](../scenarios/S12_gemma4E_4bit_quantized_snapping.md))**: Nearest-grid rounding yields zero error whenever $|\widehat{w}_{ij}-w_{ij}| < \Delta/2$ in the true coordinate frame. Because blind transcripts cannot align the unknown $\mathbf{G}\in GL(d)$ or $\mathbf{Q}\in O(d)$ without solving high-dimensional blind lattice / orthogonal dictionary recovery, exact entrywise recovery is established solely as a conditional diagnostic ($\mathcal{O}(Vd^2)$ alignment overhead).

## 4. Experimental Results Summary

GeGLU synthetic uniform 4-bit prototype (`L=2, d=32, V=128`, $\Delta\approx 0.129$, $\Delta/2\approx 0.064$; [S12](../scenarios/S12_gemma4E_4bit_quantized_snapping.md)):

| Stage | Precision / Condition | Quantitative Result | Evidential Status |
| :--- | :--- | :---: | :--- |
| Uncentered head subspace | 2–5 decimal absolute raw logits | Max pre-rounding error `8.22e-4` (2-dec) | Pure black-box (modulo $GL(d)$) |
| Oracle-aligned 4-bit snapping | 2–5 decimals + oracle $(\mathbf{G}, \Delta)$ | **`100%`** exact entrywise match (`~78×` margin) | Conditional diagnostic (non-black-box) |
| Blind entrywise snapping | Zero oracle access | Blocked by unknown $\mathbf{G}$ / $\mathbf{Q}$ rotation | Open operational boundary |

> **Hardening Guidance:** Never expose absolute raw logits (restrict to coarsened, truncated normalized probabilities) so future blind orthogonal-lattice solvers cannot leverage high-SNR uncentered subspaces.

## 5. Source Code Links

- Primary GeGLU 4-bit diagnostic: [`code/prototype_family_geglu/exp05_gemma4E_qat.py`](../code/prototype_family_geglu/exp05_gemma4E_qat.py) (SiLU control: [`code/prototype_family_silu_control/exp05_gemma4E_qat.py`](../code/prototype_family_silu_control/exp05_gemma4E_qat.py))
- Common prototype model & SVD: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) (`Transformer` L42, `svd_attack` L155)
