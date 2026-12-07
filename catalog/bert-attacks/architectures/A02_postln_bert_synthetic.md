# A02: Original-Order Post-LN BERT (Synthetic) — Multi-Tier Recovery Profile

[← Architecture Index](../02_model_architectures_index.md) · [Scenarios B02 / B06 / B07 / B08](../01_attack_scenarios_index.md) · [Catalog Home](../README.md)

| Variant Features | Applicable Regimes | Exposed Assets | Linked Scenarios |
| :--- | :--- | :--- | :--- |
| Entry LN (`word+pos+type`), Post-LN `LN_1/LN_2`, tied Dense→GELU→LN→Vocab MLM head + optional `[CLS]` pooler (`2/12, V=32`) | Pure Discrete Black-Box (K0) · Strong-Prior Grey-Box (K1, K2) · Owner Audit | K0: $\mathbf{B}\bmod GL(d-1)$; K1: centered $\mathbf{P}\boldsymbol{\delta}$; K2: full $\boldsymbol{\delta}$ (+mean) | [B02](../scenarios/B02_postln_toy_affine_mlm_head.md), [B06](../scenarios/B06_postln_frozen_baseline_ffn_bias_update.md), [B07](../scenarios/B07_postln_dual_readout_cls_encoder_beta.md), [B08](../scenarios/B08_preln_vs_postln_structural_controls.md) |

## 1. Abstract

This architecture entry maps the complete **tiered identifiability hierarchy** of faithful **original-order Post-LN BERT** (`L=2, d=12, H=3, d_ff=24, V=32`, entry LN, tied MLM head, optional `[CLS]` sentence pooler, seeds `{7, 19, 37}`) across strictly separated attacker-knowledge tiers. Under **pure discrete black-box access (K0, [B02](../scenarios/B02_postln_toy_affine_mlm_head.md))**, only the $(d-1)$-dimensional post-MLM-LN composite variation head $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T}\bmod GL(d-1)$ and offset modulo $\mathrm{col}(\mathbf{B})$ are blindly identifiable (`1.08–1.85e-15`), while **seven exact parameter symmetries** remain invisible ([B08](../scenarios/B08_preln_vs_postln_structural_controls.md)). Granting an exact frozen baseline (**K1, [B06](../scenarios/B06_postln_frozen_baseline_ffn_bias_update.md)**) allows local nonlinear LM fitting of centered final-FFN bias updates (`6.3e-15–2.8e-14`) while still losing the common mean to Post-LN `LN_2`. Exposing a second frozen `[CLS]` raw-score head (**K2, [B07](../scenarios/B07_postln_dual_readout_cls_encoder_beta.md)**) breaks MLM-only cross-module invisibility and recovers the **full** $d$-dimensional final encoder LN shift — mean included — to `9.3e-14–1.1e-12`.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Stratified Attacker Knowledge (K0 / K1 / K2)"]
        X0(["Discrete Prompts (K0: B02)"])
        X1(["Frozen Base + Prompts (K1: B06)"])
        X2(["Frozen Base + CLS Head (K2: B07)"])
    end

    subgraph MODEL["2. Original-Order Post-LN BERT (2/12, V=32)"]
        ENT["Entry LN (Word + Pos + Type Sums)"]
        BLK["Post-LN Blocks (LN1 / LN2 Erase Mean)"]
        MLM["TARGET (K0) · Composite Head B (r=d-1)"]
        CLS["EXPOSED (K2) · Frozen CLS Pooler/Head"]
    end

    subgraph REC["3. Tiered Solvers & Exact Blind Spots"]
        S0("B02 (K0): Centered SVD -> B mod GL(d-1)")
        S1("B06 (K1): LM Fit -> Centered P·delta")
        S2("B07 (K2): CLS LM -> Full delta (+Mean)")
        NEG["B08 · 7 Exact Symmetries <= 2.7e-15"]
    end

    X0 --> ENT --> BLK --> MLM --> S0
    BLK --> CLS --> S2
    X1 -. "Caches u_old,i" .-> S1
    MLM --> S1
    X2 -. "Caches h_CLS" .-> S2
    BLK -. "Unidentifiable gauges" .-> NEG

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X0,X1,X2,S0,S1,S2 known
    class MLM target
    class CLS obs
    class NEG neg
    class ENT,BLK internal
```

> **Legend:** **Blue** = Stratified attacker capabilities (K0/K1/K2) & solvers · **Red** = Blindly exposed MLM composite head $\mathbf{B}$ · **Amber** = Dual-readout `[CLS]` leak path · **Pink dashed** = 7 exact non-identifiability symmetries.

## 3. Core Idea, Workflow, and Derived Complexity (Tiered Synthesis)

| Tier & Scenario | Attacker Prior | Identifiable Target | Derived Queries | Derived Client Time | Derived Client Space |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **K0 — [B02](../scenarios/B02_postln_toy_affine_mlm_head.md)** | Architecture & $d$ only (pure black-box) | $\mathbf{B} = \mathbf{E}\mathbf{\Gamma}_m\mathbf{T}\bmod GL(d-1)$, offset mod $\mathrm{col}(\mathbf{B})$, ranks `d-1/d` | $N \ge d$ (`64` used) | $\mathcal{O}\bigl(NV\min(N,V)\bigr)$ | $\mathcal{O}(NV)$ |
| **K1 — [B06](../scenarios/B06_postln_frozen_baseline_ffn_bias_update.md)** | Exact frozen baseline + MLM head | Centered final-FFN bias update $\mathbf{P}\boldsymbol{\delta} = \mathbf{T}\mathbf{p}$ (mean lost to `LN_2`) | $N$ (`12` used) | $\mathcal{O}\bigl(N L C_{\mathrm{blk}} + I_{\mathrm{lm}} N(V d^2 + d^3)\bigr)$ | $\mathcal{O}(N V d + d^2)$ |
| **K2 — [B07](../scenarios/B07_postln_dual_readout_cls_encoder_beta.md)** | K1 + frozen known `[CLS]` head | **Full** final encoder LN shift $\boldsymbol{\delta}\in\mathbb{R}^d$ (incl. mean; breaks MLM invariance) | $N \ge \lceil d/C_{\mathrm{cls}}\rceil$ (`16` used) | $\mathcal{O}\bigl(N L C_{\mathrm{blk}} + I_{\mathrm{lm}} N d^3\bigr)$ | $\mathcal{O}(N C_{\mathrm{cls}} d + d^2)$ |
| **Cond. Bound — [B08](../scenarios/B08_preln_vs_postln_structural_controls.md)** | Known exact $(\mathbf{B}, \mathbf{c}, \epsilon_m>0)$ | Per-query centered **post-GELU** feature $\mathbf{P}\mathbf{v}$ (not $\mathbf{h}$ due to GELU non-injectivity) | $N$ (`1`/query) | $\mathcal{O}(V d^2)$ setup + $\mathcal{O}(Vd)$/query | $\mathcal{O}(Vd)$ |

### Exact Structural Boundaries Governing All Post-LN BERT Models

1. **Seven Exact Non-Identifiability Symmetries ([B08](../scenarios/B08_preln_vs_postln_structural_controls.md))**: Key bias shifts, Q/K & V/O basis gauges, Post-LN attention/FFN common-mean bias shifts, MLM $\boldsymbol{\beta}_m$ vs. vocabulary bias compensation, position vs. token-type embedding transfer, tied word vs. position transfer (invisible under logprobs), and final encoder $\boldsymbol{\beta}_e$ vs. MLM dense bias $\mathbf{a}$ compensation (invisible to MLM-only) all yield `0` to `2.67e-15` output change.
2. **Non-Injective MLM Bridge**: Even with full oracle knowledge of the MLM head, inverting $\mathbf{z}$ stops at centered post-GELU features $\mathbf{P}\mathbf{v}$ because MLM LN deletes $\mathrm{mean}(\mathbf{v})$ and GELU is non-injective on $\mathbb{R}$.
3. **Dual-Readout Risk**: Attaching a second frozen task head (`[CLS]` sentiment/NLI/classification returning raw scores) to a shared BERT encoder eliminates cross-module invisibility between encoder LN bias and MLM dense bias.

## 4. Experimental Results Summary

Across 3 independent random seeds (`{7, 19, 37}`) on `L=2, d=12, H=3, d_ff=24, V=32, T=6`:

| Scenario | Tier | Queries | Headline Recovery Accuracy | Structural Boundary Verified |
| :---: | :---: | :---: | :--- | :--- |
| [B02](../scenarios/B02_postln_toy_affine_mlm_head.md) | **K0** | `64` train / `16` test | Ranks `12/11` (`gap 6.45e12–8.19e13`); aligned **`1.08–1.85e-15`**; held-out **`3.72–7.33e-16`** | Cannot separate $\mathbf{E}$, $\boldsymbol{\gamma}_m$, $\boldsymbol{\beta}_m$, $\mathbf{b}$, or encoder layers |
| [B06](../scenarios/B06_postln_frozen_baseline_ffn_bias_update.md) | **K1** | `12` (`6` LM evals) | Centered $\mathbf{P}\boldsymbol{\delta}$ rel. err **`6.31e-15–2.81e-14`**; logit resid `2.29–3.51e-16` | True means (`0.193–0.222`) remain strictly invisible (`~1e-18`) |
| [B07](../scenarios/B07_postln_dual_readout_cls_encoder_beta.md) | **K2** | `16` (`7–10` evals) | Full $\boldsymbol{\delta}$ rel. err **`9.25e-14–1.05e-12`** (mean err `7.6e-16–1.6e-14`) | MLM remains completely blind (`1.33–1.55e-15` max diff) |
| [B08](../scenarios/B08_preln_vs_postln_structural_controls.md) | **Audit** | `18` / control | 7 symmetries **`<= 2.67e-15`**; bidir. TV `0.00153–0.25934` (`0` when masked) | Tied word↔pos: raw `0.249–0.306` vs. logp `<= 2.67e-15` |

> **Hardening Guidance:** Do not return complete vocabulary logit vectors; return hard labels or coarse probabilities on `[CLS]` classifiers instead of raw floating-point scores; avoid co-hosting multiple frozen task heads on a shared private encoder when hiding version diffs.

## 5. Source Code Links

- NumPy Post-LN BERT & K0/K1/K2 runner: [`code/postln_discrete_mlm_recovery/postln_bert_numpy.py`](../code/postln_discrete_mlm_recovery/postln_bert_numpy.py) (`BertConfig` L31, `PostLNBertNumpy` L46), [`code/postln_discrete_mlm_recovery/run_bert_token_recovery.py`](../code/postln_discrete_mlm_recovery/run_bert_token_recovery.py) (`BertScoreOracle` L66, `recover_affine_mlm_head` L96, `recover_ffn_bias_update` L174, `recover_encoder_beta_with_cls` L252, `main` L331)
- Exact symmetry validator & PyTorch dual-readout controls: [`code/postln_discrete_mlm_recovery/validate_bert_recovery.py`](../code/postln_discrete_mlm_recovery/validate_bert_recovery.py) (`structural_controls` L30, `main` L104), [`code/bert_structural_audits/bert_postln_readouts.py`](../code/bert_structural_audits/bert_postln_readouts.py) (`ToyBert` L22, `compare` L60, `run_seed` L71)
