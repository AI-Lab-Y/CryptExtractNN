# S09: Gemma 3-Style Prototype Text Vocabulary-Head Recovery

[← Scenario Index](../01_attack_scenarios_index.md) · [Architecture A03](../architectures/A03_gemma3.md) · [Catalog Home](../README.md)

| Target Model | Access Regime | Asset Class | Headline Metric | Paper Reference |
| :--- | :--- | :---: | :--- | :--- |
| Gemma 3-style (`6/32, V=128`, 5:1 SWA + QK-Norm) | **Pure Discrete Black-Box (Regime I)** | Class A | `e_align = 5.93e-10` (uncapped 8-dec logp) | Sec. 4.4, Table 5 |

## 1. Abstract

Gemma 3 modifies the internal transformer body with 5:1 alternating local sliding-window / global attention and QK-Normalization while disabling final soft-capping on text readouts. Under **pure discrete black-box (Regime I)** access on the `L=6, d=32, V=128` prototype, querying full 8-decimal log probabilities with zero-bias discrete text prefixes and running centered SVD achieves `e_align = 5.93e-10`, confirming that internal attention restructuring and QK-Norm do not mitigate tied linear head exposure.

## 2. Architecture & Threat-Surface Diagram

```mermaid
flowchart TB
    subgraph CTRL["1. Attacker Inputs — Regime I"]
        X(["Discrete Text Prefixes x (n >= d)"])
        K("Prior: Uncapped Text Readout")
    end
    subgraph MODEL["2. Target Gemma 3 Prototype"]
        EMB["Tied Embedding E"]
        BODY["6 Layers: 5:1 SWA + QK-Norm + GeGLU"]
        RN{{"Final-RMSNorm"}}
        HEAD["TARGET · Uncapped Head S = col(P·E)"]
    end
    subgraph REC["3. Output & Offline Recovery"]
        OUT(["Full-Vocab 8-dec Log Probabilities"])
        SVD("Center P·L -> Thin SVD -> W_hat")
    end
    X --> EMB --> BODY --> RN --> HEAD --> OUT --> SVD
    K -. "Linear readout" .-> SVD
    HEAD -. "Tied weights E" .-> EMB
    style CTRL fill:#f0f7ff,stroke:#91caff,stroke-width:1px
    style MODEL fill:#fafafa,stroke:#d9d9d9,stroke-width:1px
    style REC fill:#fffbf0,stroke:#ffd591,stroke-width:1px
    classDef known fill:#e6f4ff,stroke:#1677ff,stroke-width:2px,color:#003a8c
    classDef target fill:#fff1f0,stroke:#cf1322,stroke-width:2.5px,color:#820014
    classDef obs fill:#fff7e6,stroke:#d46b08,stroke-width:2px,color:#873800
    classDef cond fill:#f9f0ff,stroke:#722ed1,stroke-width:2px,color:#391085
    classDef neg fill:#fff0f6,stroke:#c41d7f,stroke-width:2px,stroke-dasharray: 5 5,color:#780650
    classDef internal fill:#f5f5f5,stroke:#8c8c8c,stroke-width:1.5px,color:#262626
    class X,K,SVD known
    class EMB,HEAD target
    class OUT obs
    class BODY,RN internal
```

> **Legend:** **Blue** = Attacker text queries and centered SVD · **Red** = Tied vocabulary subspace $\mathcal{S}$ · **Amber** = Full 8-dec log probabilities.

## 3. Core Idea, Workflow, and Complexity

### Mathematical Principle (Proposition 1(a) Transfer)

Internal changes such as 5:1 local/global attention masks and QK-Normalization affect only how hidden states $\mathbf{h}(x)$ are computed before the final projection. As long as the final readout remains uncapped linear $\mathbf{z} = \mathbf{E}\mathbf{h}$ and discrete text prompts excite a full-rank hidden matrix $\mathbf{H} \in \mathbb{R}^{d\times n}$, $\mathbf{P}\mathbf{L} = (\mathbf{P}\mathbf{E})\mathbf{H}$ identifies $\mathcal{S} = \mathrm{col}(\mathbf{P}\mathbf{E})$ identically to [S01](S01_gemma1_linear_head.md).

### Algorithmic Workflow

1. Submit $n \ge d$ zero-bias discrete text sequences (strictly excluding continuous vision inputs).
2. Collect full-vocabulary 8-decimal log-probability matrix $\mathbf{L}\in\mathbb{R}^{V\times n}$.
3. Apply implicit vocabulary centering $\mathbf{P}\mathbf{L}$ and extract the leading $d$ left singular vectors via thin SVD.

### Complexity (Appendix A, Table 10)

| Resource | Complexity | Notes |
| :--- | :--- | :--- |
| **Logical Queries $N$** | $n \ge d$ | One full-vocab logp call per prefix |
| **Client Time** | $\mathcal{O}(Vn\mu)$ | Thin SVD with $\mu = \min(V, n)$ |
| **Client Space** | $\mathcal{O}(Vn)$ | Implicit centering without $V\times V$ storage |

## 4. Experimental Results

GeGLU Gemma 3-style prototype (`L=6, d=32, V=128`; Table 5):

| Model Configuration | Interface | Target | $e_{\mathrm{align}}$ | Finding |
| :--- | :--- | :---: | :---: | :--- |
| Gemma 3-style (`6/32, V=128`) | Uncapped full 8-dec logp | Centered $\mathcal{S}$ | **`5.93e-10`** | Matches Gemma 1 baseline; 5:1 SWA and QK-Norm do not block head recovery |

> **Scope Note:** The raw prototype script also contains an exploratory continuous vision branch excluded from the paper's discrete-input threat model; only the discrete text branch belongs to this scenario. Real-checkpoint validation at `268M` scale is covered in [S10](S10_gemma3_270m_real_checkpoint_head.md).

## 5. Source Code Links

- Prototype text-head script (GeGLU): [`code/prototype_family_geglu/exp03_gemma3.py`](../code/prototype_family_geglu/exp03_gemma3.py) (SiLU control: [`code/prototype_family_silu_control/exp03_gemma3.py`](../code/prototype_family_silu_control/exp03_gemma3.py))
- Common SVD & alignment routines: [`code/prototype_family_geglu/common.py`](../code/prototype_family_geglu/common.py) — `svd_attack` (L155), `align_metrics` (L166)
