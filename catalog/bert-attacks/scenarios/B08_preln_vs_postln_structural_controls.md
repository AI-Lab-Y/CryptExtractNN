# B08: Pre-LN vs. Post-LN BERT — Exact Non-Identifiability Symmetries, Bidirectional Probing & Conditional Feature Inversion

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A01](../architectures/A01_preln_bert_encoder.md) · [Architecture A02](../architectures/A02_postln_bert_synthetic.md) · [Catalog Home](../README.md)

| Target Models | Access Regime | Scope | Headline Findings | Source Reference |
| :--- | :--- | :--- | :--- | :--- |
| Matched Pre-LN & Post-LN BERT (`2/12, H=3, V=32`, 3 seeds) | **Owner Structural Audit & Conditional Bounds** | Negative boundaries, bidirectional probes & conditional $\mathbf{P}\mathbf{v}$ | 7 exact symmetries (`<= 2.67e-15`); bidir. TV `0.0015–0.751`; Pre/Post FFN `0.584` vs `2.2e-15` | `bert_structural_audits/`, `validate_bert_recovery.py` |

## 1. Abstract

To prevent overclaiming what discrete MLM APIs reveal about BERT internals, this scenario consolidates all **exact non-identifiability counterexamples**, **bidirectional cross-sentence probing controls**, **Pre-LN vs. Post-LN normalization contrasts**, and **conditional activation-inversion bounds** audited across matched `2/12, H=3, d_ff=24, V=32` encoders (seeds `{7, 19, 37}`). Owner-side paired experiments verify **seven exact parameter symmetries** to machine precision (`0` to `2.67e-15`), show that right-sentence token substitutions measurably alter masked distributions without localizing attention heads/Q/K weights, prove that uniform final-FFN bias shifts leak in Pre-LN (`0.584`) yet vanish completely in Post-LN (`2.22e-15`), and show that even knowing the full MLM head $(\mathbf{B}, \mathbf{c}, \epsilon_m > 0)$ only recovers centered post-GELU features $\mathbf{P}\mathbf{v}$ rather than encoder states $\mathbf{h}$.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Paired Probes & Owner Symmetry Audits"]
        X(["Paired Inputs: [CLS, L, MASK, SEP, R]"])
        OWN("Owner Edits: 7 Symmetries & Key Mask")
    end

    subgraph MODEL["2. Matched Pre-LN vs. Post-LN BERT (2/12)"]
        SYM["SYMMETRIES · Key Bias, QK/VO, Shifts"]
        NORM{{"Normalization Split: Pre-LN vs. Post-LN"}}
        MLM["MLM: Dense -> Non-Inj. GELU -> LN -> E"]
    end

    subgraph REC["3. Verified Boundaries & Conditional Inversion"]
        OUT(["MLM Raw Logits / Logprobs / Optional CLS"])
        BIDIR("Bidir. Context: TV 0.0015-0.751")
        INV["COND. KNOWN HEAD · P·v Only (Not h)"]
        NEG["INVISIBLE · 7 Symmetries <= 2.7e-15"]
    end

    X --> SYM --> NORM --> MLM --> OUT
    OWN -. "Exact counterexamples" .-> SYM
    OUT --> BIDIR
    OUT --> NEG
    OUT -. "Given exact B, c, eps_m > 0" .-> INV

    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,OWN,BIDIR known
    class OUT obs
    class INV cond
    class SYM,NEG neg
    class NORM,MLM internal
```

> **Legend:** **Blue** = Paired context probes & owner edits · **Pink dashed** = 7 exact non-identifiability symmetries · **Purple** = Conditional post-GELU feature inversion (requires known head) · **Amber** = Public MLM / CLS observations.

## 3. Core Idea, Verified Symmetries, and Derived Complexity

### Seven Exact Non-Identifiability Symmetries (Mathematical Counterexamples)

1. **Key bias $\mathbf{b}_k \mapsto \mathbf{b}_k + \boldsymbol{\delta}$**: Shifts every visible key's dot-product score by $\mathbf{q}_i^{\mathsf{T}}\boldsymbol{\delta}/\sqrt{d_{\mathrm{head}}}$, identically canceled by attention softmax (even with attention probabilities exposed).
2. **Q/K & V/O basis gauges & head/FFN permutations**: $(\mathbf{S}\mathbf{W}_q, \mathbf{S}^{-\mathsf{T}}\mathbf{W}_k)$ and $(\mathbf{R}\mathbf{W}_v, \mathbf{W}_o\mathbf{R}^{-1})$ preserve outputs identically.
3. **Post-LN attention/FFN common-mean bias ($\mathbf{b}_o + c\mathbf{1}$, $\mathbf{b}_2 + c\mathbf{1}$)**: Erased immediately by the subsequent Post-LN (`LN_1` / `LN_2`); **visible** in Pre-LN final FFN because no final encoder LN follows it.
4. **MLM $\boldsymbol{\beta}_m$ vs. vocabulary bias $\mathbf{b}$**: $(\boldsymbol{\beta}_m + \boldsymbol{\delta}, \mathbf{b} - \mathbf{E}\boldsymbol{\delta})$ preserves $\mathbf{E}\boldsymbol{\beta}_m + \mathbf{b}$ and all raw MLM logits identically.
5. **Position vs. token-type embedding transfer**: $(\mathbf{E}_{\mathrm{pos}} - \boldsymbol{\delta}, \mathbf{E}_{\mathrm{type}} + \boldsymbol{\delta})$ preserves entry sums and all raw logits.
6. **Tied word vs. position transfer**: $(\mathbf{E}_{\mathrm{word}} + \boldsymbol{\delta}, \mathbf{E}_{\mathrm{pos}} - \boldsymbol{\delta})$ preserves encoder sums and adds a context-dependent uniform scalar $\boldsymbol{\delta}^{\mathsf{T}}\mathbf{y}$ across all vocabulary rows — **visible in raw logits**, **strictly invisible in logprobs/probabilities**.
7. **Final encoder $\boldsymbol{\beta}_e$ vs. MLM dense bias $\mathbf{a}$**: $(\boldsymbol{\beta}_e + \boldsymbol{\delta}, \mathbf{a} - \mathbf{A}\boldsymbol{\delta})$ is strictly invisible to all MLM positions, broken only by an extra readout ([B07](B07_postln_dual_readout_cls_encoder_beta.md)).

### Conditional Post-GELU Feature Inversion (Given Known Exact $\mathbf{B}, \mathbf{c}, \epsilon_m > 0$)

If the MLM readout $(\mathbf{B}, \mathbf{c}, \epsilon_m > 0)$ is known and $\mathbf{B}$ has full column rank, each query yields $\mathbf{s} = \mathbf{B}^{+}(\mathbf{z}-\mathbf{c})$ and radially inverts $\epsilon_m > 0$ via:

$$\mathbf{r} = \sqrt{\frac{d\,\epsilon_m}{d - \|\mathbf{s}\|_2^2}}\,\mathbf{s}, \qquad \mathbf{P}\mathbf{v} = \mathbf{T}\mathbf{r}$$

recovering centered **post-GELU** features $\mathbf{P}\mathbf{v}$ — yet **not** encoder state $\mathbf{h}$ because MLM LN deletes mean($\mathbf{v}$) and GELU is non-injective on $\mathbb{R}$.

### Derived Complexity *(Derived from `bert_postln_readouts.py`, `bert_paired_controls.py`, and Eq. above)*

| Protocol | Logical Queries | Client-Side Time | Client-Side Space |
| :--- | :--- | :--- | :--- |
| **Bidirectional Context Probes** ($P_{\mathrm{pair}}$ sentence pairs) | $2 P_{\mathrm{pair}}$ (`18` calls for 9 pairs) | $\mathcal{O}(P_{\mathrm{pair}} V)$ (TV & max diff) | $\mathcal{O}(V)$ |
| **Conditional $\mathbf{P}\mathbf{v}$ Inversion** ($N$ target queries, known head) | $N$ queries (`1` per target input) | Setup $\mathbf{B}^{+}$: $\mathcal{O}(V d^2)$ + per-query $\mathcal{O}(Vd)$ | $\mathcal{O}(V d)$ |

## 4. Experimental Results

Matched Pre-LN & Post-LN `2/12, H=3, d_ff=24, V=32` controls across seeds `{7, 19, 37}` (`9` pairs per test):

| Audited Phenomenon / Symmetry | Observed Metric | Measured Value | Interpretation |
| :--- | :--- | :---: | :--- |
| Cross-sentence right-word swap (Post-LN / Pre-LN) | MLM TV distance | `0.00153–0.25934` / `0.11301–0.75104` | Confirms cross-position attention; does not localize head/Q/K |
| Right-word masked at all layers (negative control) | MLM TV distance | **`0`** (exact) | Proves cross-sentence signal flows solely via self-attention |
| First-head key bias `+0.25` | Max MLM raw logit diff | **`4.44e-16`** (`< 2.5e-15` Pre-LN) | Exact non-identifiability (Symmetry 1) |
| Uniform final-FFN bias `+0.125·1` (Post-LN vs. Pre-LN) | Max MLM raw logit diff | **`0`–`2.22e-15`** vs. **`0.58417`** | Sharp Post-LN vs. Pre-LN architectural divergence |
| MLM $\boldsymbol{\beta}_m$ + vocab bias compensation | Max MLM raw logit diff | **`4.44e-16`** | Exact non-identifiability (Symmetry 4) |
| Position ↔ token-type transfer | Max MLM raw logit diff | **`8.88e-16`** | Exact non-identifiability (Symmetry 5) |
| Tied word ↔ position transfer | Raw vs. Logprob max diff | Raw **`0.249–0.306`** / Logp **`1.78–2.67e-15`** | Interface-dependent visibility (Symmetry 6) |
| Final encoder $\boldsymbol{\beta}_e$ + MLM $\mathbf{a}$ compensation | MLM vs. `[CLS]` diff | MLM **`8.88e-16`–`1.78e-15`** / CLS TV `5.66e-4–9.40e-3` | Exact MLM blind spot broken by dual readout ([B07](B07_postln_dual_readout_cls_encoder_beta.md)) |

## 5. Source Code Links

- Post-LN dual-readout & symmetry controls (PyTorch): [`code/bert_structural_audits/bert_postln_readouts.py`](../code/bert_structural_audits/bert_postln_readouts.py) — `ToyBert` (L22), `compare` (L60), `run_seed` (L71)
- Pre-LN matched forward controls (NumPy): [`code/bert_structural_audits/bert_paired_controls.py`](../code/bert_structural_audits/bert_paired_controls.py) — `MaskedFixture` (L22), `run_seed` (L76)
- NumPy exact symmetry verifier: [`code/postln_discrete_mlm_recovery/validate_bert_recovery.py`](../code/postln_discrete_mlm_recovery/validate_bert_recovery.py) — `structural_controls` (L30)
- Shared MLM readout fixture: [`code/bert_structural_audits/cases_mlm.py`](../code/bert_structural_audits/cases_mlm.py) — `_masked_case` (L12)
