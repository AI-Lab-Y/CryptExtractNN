# S15: PaliGemma 2-Style Bidirectional Prefix Soft-Capped Head Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A08](../architectures/A08_paligemma2.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| PaliGemma 2-style (`4/32, V=128`, 2-pos bidir. prefix, `c=30`) | **Pure Discrete Black-Box (Regime I)** | Class A | `e_align = 6.33e-10` (8-dec absolute capped logits) | Sec. 4.4, Table 5 |

## 1. Abstract

PaliGemma 2 equips a Gemma 2 soft-capped backbone with a Prefix-LM attention mask: bidirectional self-attention across prefix positions followed by causal attention over generated tokens. Under **pure discrete text-only black-box (Regime I)** queries (zero continuous image embeddings), this scenario tests a 2-position bidirectional text-prefix prototype (`L=4, d=32, V=128`, `c=30`). Because prefix bidirectional masking acts strictly upstream of the final soft-capped readout $\mathbf{u} = g_c(\mathbf{E}\mathbf{h})$, Gemma 2's closed-form pointwise $\mathrm{arctanh}$ inversion ([S03](S03_gemma2_abs_capped_logits.md)) transfers verbatim, achieving `e_align = 6.33e-10`.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Text Prefixes (No Vision)"])
        K("Known Cap Constant: c = 30")
    end
    subgraph MODEL["2. PaliGemma 2 Text Prototype"]
        BODY["2-Pos Bidir. Prefix + Causal Suffix"]
        HEAD["TARGET · Pre-Cap Head S = col(P·E)"]
        CAP{{"Soft Cap: u = c·tanh(z/c)"}}
    end
    subgraph REC["3. Output & Gemma 2 Transfer"]
        OUT(["Full 8-dec Absolute Capped Logits"])
        INV("c·arctanh(u/c) -> SVD (Same as S03)")
    end
    X --> BODY --> HEAD --> CAP --> OUT --> INV
    K -. "Direct inverse" .-> INV
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,INV known
    class HEAD target
    class OUT obs
    class BODY,CAP internal
```

> **Legend:** **Blue** = Discrete text queries, public cap $c=30$, and pointwise inverse · **Red** = Pre-cap target subspace $\mathcal{S}$ · **Amber** = Full 8-dec absolute capped logits.

## 3. Core Idea, Workflow, and Complexity

### Core Idea

Applying a 2-position bidirectional mask changes internal token-to-token attention weights prior to the final hidden state $\mathbf{h}(x)$ but leaves the terminal readout equation $\mathbf{u}(x) = g_c(\mathbf{E}\mathbf{h}(x))$ untouched. Therefore, every Gemma 2 head-recovery protocol ([S03](S03_gemma2_abs_capped_logits.md)–[S08](S08_gemma2_top1_post_cap_bias.md)) transfers directly to PaliGemma 2's text endpoint.

### Algorithmic Workflow

1. Submit $n \ge d$ zero-bias discrete text prompts to the 2-position bidirectional-prefix decoder.
2. Collect full-vocabulary 8-decimal absolute capped logits $\widetilde{\mathbf{U}}$.
3. Clip safely inside $(-c, c)$, invert via $\widehat{\mathbf{Z}} = c\,\mathrm{arctanh}(\widetilde{\mathbf{U}}/c)$, implicitly center $\mathbf{P}\widehat{\mathbf{Z}}$, and compute thin SVD.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ | Identical to Gemma 2 absolute capped ([S03](S03_gemma2_abs_capped_logits.md)) |
| **Client Time** | $\mathcal{O}(Vn\mu)$ | Pointwise `arctanh` $\mathcal{O}(Vn)$ + thin SVD ($\mu = \min(V, n)$) |
| **Client Space** | $\mathcal{O}(Vn)$ | Stores score matrix only |

## 4. Experimental Results

GeGLU PaliGemma 2-style text-only prototype (`L=4, d=32, V=128`, 2-position bidirectional prefix, `c=30`; Table 5):

| Model Configuration | Observation Interface | Target | $e_{\mathrm{align}}$ | Comparison |
| :--- | :--- | :---: | :---: | :--- |
| PaliGemma 2-style (`4/32, V=128`) | Full 8-dec capped logits (2-pos bidir. text prefix) | Centered $\mathcal{S}$ | **`6.33e-10`** | Matches causal Gemma 2 (`6.30e-10` in [S03](S03_gemma2_abs_capped_logits.md)) |

> **Deployment Transfer:** If the endpoint exposes normalized log probabilities or `logit_bias` instead of absolute capped logits, recovery reduces directly to [S04](S04_gemma2_full_normalized_scores.md) or [S05](S05_gemma2_topk_pre_cap_bias.md)–[S08](S08_gemma2_top1_post_cap_bias.md).

## 5. Source Code Links

- Primary GeGLU script: [`code/prototype_family_geglu/exp09_paligemma.py`](../code/prototype_family_geglu/exp09_paligemma.py)
- Matched SiLU control: [`code/prototype_family_silu_control/exp09_paligemma.py`](../code/prototype_family_silu_control/exp09_paligemma.py)
- Common model & SVD utilities: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `Transformer` (L42), `svd_attack` (L155)
