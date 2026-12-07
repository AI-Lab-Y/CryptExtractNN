# BERT Parameter-Recovery Attacks: Web-Ready Catalog & Complexity Reference

A structured, web-optimized catalog of every **BERT (Encoder-Only)** parameter-recovery attack, strong-prior grey-box update audit, real-checkpoint evaluation (`BERT-Tiny`), exact non-identifiability boundary, and first-principles asymptotic complexity derivation collected from `method_summary/`.

## Catalog Navigation

| Document | Scope | What You Will Find |
| :--- | :--- | :--- |
| **[Document 1 — Attack Scenarios Index](01_attack_scenarios_index.md)** | **8 scenarios (`B01`–`B08`)** | One structured entry per `(BERT variant + attacker knowledge/interface + recovery target)` with links to 8 detailed reports in [`scenarios/`](scenarios/) |
| **[Document 2 — Model Architectures Index](02_model_architectures_index.md)** | **3 BERT variants (`A01`–`A03`)** | Generalized architecture-level risk synthesis (Pre-LN BERT, Original Post-LN Synthetic BERT, Real Pretrained `BERT-Tiny`) in [`architectures/`](architectures/) |
| **[Source Code Repository](code/README.md)** | **19 Python files** | Clean, source-only reference codebase spanning continuous cryptanalysis, discrete MLM recovery, structural audits, and `BERT-Tiny` real-checkpoint evaluation |

## Access-Regime & Threat-Model Classification

BERT extraction claims depend critically on separating **continuous residual-state oracles** from **discrete token MLM APIs** and **strong-prior grey-box version audits**:

| Classification | Definition | Scenarios |
| :--- | :--- | :--- |
| **Continuous-Input Black-Box Oracle** | Zero weight/activation/gradient access, but attacker submits arbitrary real post-embedding matrices $X\in\mathbb{R}^{d\times n}$ and reads full final residual vectors in FP64. Strictly stronger than discrete APIs. | B01 |
| **Pure Discrete Black-Box (K0 / Regime I)** | Zero weight/activation access; attacker submits discrete token IDs containing `[MASK]` and reads full-vocabulary MLM raw logits or probabilities at `[MASK]` (FP64, FP32, or BF16). | B02, B03, B04, B05 |
| **Strong-Prior Grey-Box (K1 / K2)** | Attacker knows the **entire frozen baseline checkpoint** (and optional frozen `[CLS]` head in K2) while querying the privately updated target strictly via discrete tokens (narrow single-parameter version-diff audit). | B06 (K1 MLM-only), B07 (K2 dual readout) |
| **Owner-Side Structural Audit & Conditional Bounds** | Owner-constructed parameter-symmetry counterexamples, paired cross-sentence attention probes, and conditional known-head activation inversion (establishes exact non-identifiability boundaries). | B08 |

## Complexity Derivation Policy

Several original BERT experiment notes did not provide formal asymptotic query, client-time, or client-space complexity bounds. In every report below, we derive explicit asymptotic bounds **directly from the actual implemented Python algorithms** (distinguishing logical sequence evaluations from batched `segments` calls in B01, exact finite-difference LM Jacobian costs in B06–B07, and thin SVD / dual-Gram bounds in B02–B05) and label derived bounds explicitly.

## Diagram Visual Legend

Every report uses a compact top-to-bottom (`flowchart TB`) 3-tier Mermaid diagram engineered for crisp web readability:

- **Blue** — Attacker-known priors, permitted inputs/controls, or offline solvers
- **Red (thick border)** — Confidential recovery target parameters or subspaces
- **Amber** — Returned API observation field
- **Purple** — Conditional known-head / owner-side diagnostic branch
- **Pink (dashed border)** — Exact non-identifiability symmetry or operational failure boundary
- **Gray** — Unknown black-box internal layers
