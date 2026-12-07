# Discrete Black-Box Partial Parameter Recovery Across Gemma-Style Architectures

A web-friendly structured catalog of every discrete-input parameter-recovery attack, conditional diagnostic, operational boundary, and source script from *Partial Parameter Recovery from Gemma-Style Architectures via Black-Box Queries: Identifiability and Limits*.

## Catalog Navigation

| Document | Scope | What You Will Find |
| :--- | :--- | :--- |
| **[Document 1 — Attack Scenarios Index](01_attack_scenarios_index.md)** | **17 scenarios (`S01`–`S17`)** | One structured entry per `(architecture + attacker knowledge/control + recovery target)` with links to 17 detailed Markdown reports in [`scenarios/`](scenarios/) |
| **[Document 2 — Model Architectures Index](02_model_architectures_index.md)** | **9 architecture families (`A01`–`A09`)** | Generalized architecture-level risk profiles synthesizing all interfaces, asset classes, and defenses in [`architectures/`](architectures/) |
| **[Source Code Repository](code/README.md)** | **34 Python files** | Clean, source-only reference codebase (`prototype_family_geglu/`, `prototype_family_silu_control/`, `gemma2_multiseed_restricted/`, `gemma3_270m_real_checkpoint/`, `verification_and_ablations/`) |

## Access-Regime & Trust-Boundary Classification

To prevent vague "black-box" labels from hiding critical API differences, every scenario is explicitly classified using the paper's discrete-interface tuple $(\mathcal{K}, \mathcal{U}, \mathcal{O})$ (prior knowledge, permitted discrete controls, and response policy):

| Classification | Definition | Scenarios |
| :--- | :--- | :--- |
| **Pure Discrete Black-Box (Regime I)** | Zero access to weights, gradients, or activations; public architecture/tokenizer prior $\mathcal{K}$ + single-model zero-bias discrete token queries $\mathcal{U}$. | S01–S04, S09–S10, S11 (single-config head), S13 (head & raw probes), S15, S16 |
| **Enhanced-Control Black-Box (Regime II)** | Still zero weight/gradient/activation access, but API exposes real-valued `logit_bias`, paired weight-sharing elastic widths, or multi-step absolute raw logits. | S05–S08, S11 (paired widths), S14 |
| **Grey-Box** | Combines black-box discrete querying with full white-box knowledge of the public open-weight base checkpoint $\mathbf{E}_0$. | S17 |
| **Conditional Diagnostic (Non-End-to-End Black-Box)** | Introduces privileged calibration prior to or during estimation (oracle basis/grid alignment, ground-truth embedding-distance normalization, or final-layer-only toggle); isolates error mechanisms rather than claiming blind extraction. | S11 (final-layer diagnostic), S12 (oracle 4-bit snapping), S13 (truth-norm AUROC) |

## Confidential Asset Classes

- **Class A — Shared Vocabulary-Head Subspace, Width, and Row Geometry**: Centered head subspace $\mathcal{S} = \mathrm{col}(\mathbf{P}\mathbf{E}) = \mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}})$, configured hidden width $d$, uncentered $\mathrm{col}(\mathbf{E})$, and Final-RMSNorm gauge-fixed effective head $\mathbf{E}_{\mathrm{eff}} \bmod O(d)$ (transferring to $\mathbf{E} \bmod O(d)\times\mathbb{R}_+$ under equal gain magnitudes).
- **Class B — Architecture-Specific Internal Assets**: Outer MatFormer FFN subspace $\mathcal{S}_{\mathrm{extra}} = \mathrm{col}(\mathbf{P}\mathbf{E}_{\mathrm{eff}}\mathbf{D})$, standalone RG-LRU decay spectra $\mathrm{spec}(\mathbf{A}_q)$, and sparse MoE routing-switch boundaries.
- **Class C — Public-Base Fine-Tuning Shift**: Exact orthogonal-complement column space $\mathrm{col}\bigl((\mathbf{I}_V - \mathbf{\Pi}_0)\mathbf{P}\,\Delta\mathbf{E}\bigr)$ of private updates relative to a public parent checkpoint $\mathbf{E}_0$.

## Diagram Visual Legend

Every report in `scenarios/` and `architectures/` uses a clean top-to-bottom (`flowchart TB`) Mermaid architecture diagram grouped into three tiers so it renders crisply on web pages without horizontal squishing:

- **Blue** — Attacker-known priors, permitted API controls, or offline recovery algorithms
- **Red (thick border)** — Confidential recovery target parameters or subspaces
- **Amber** — Returned API observation field
- **Purple** — Conditional truth-assisted diagnostic branch (non-black-box)
- **Pink (dashed border)** — Empirical negative boundary or exact algebraic blind spot
- **Gray** — Unknown black-box internal layers
