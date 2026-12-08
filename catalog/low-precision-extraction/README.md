# Low-Precision Transformer Parameter Extraction: Web-Ready Catalog & Empirical Boundaries

A structured, web-ready catalog of **low-precision black-box Transformer parameter-extraction attacks, real pretrained checkpoint recoveries, and formal precision/identifiability boundaries** across four major Transformer families (`Pythia`, `GPT-2`, `Qwen2.5`, and `T5`). Every result enforces strict **online IEEE-754 `FP64`, native `FP32` (23-bit), or explicit sub-`FP32` (`FP16`/`BF16`/`TF32`/AMP)** inference on the target model with runtime dtype auditing and zero ground-truth leakage.

## Catalog Navigation

| Document | Scope | What You Will Find |
| :--- | :--- | :--- |
| **[Document 1 — Attack Scenarios Index](01_attack_scenarios_index.md)** | **12 scenarios (`LP01`–`LP12`)** | One structured entry per `(architecture family + weight source + interface + online precision + recovery scope)` linking to 12 detailed Markdown reports in [`scenarios/`](scenarios/) |
| **[Website Integration Entries (`entries.json`)](entries.json)** | **12 bilingual entries** | Validated JSON array matching `src/data/results.ts` (`isRealModel`, `category`, `scenario`, `status`, bilingual fields) ready to merge into the `CryptExtractNN` showcase |
| **[Detailed Scenario Reports](scenarios/)** | **`LP01`–`LP12` (12 `.md` files)** | Individual self-contained technical reports with 3-tier Mermaid diagrams, mathematical principles, workflows, quantitative tables, explicit boundaries, and source links |
| **[Source Code Repository](code/README.md)** | **`128` `.py` files + `3` manifests** | Clean, source-only reference codebase (`shared_tools/` + 15 experiment directories organized by model family; zero weights, logs, or caches) |

## Threat-Model & Online-Precision Policy

To avoid vague "black-box" or "low-precision" claims, every report separates **interface access** (`CryptExtractNN` Scenarios 2 and 3), **online vs. offline arithmetic precision**, **weight source**, and **recovery scope**:

| Classification | Definition | Scenarios |
| :--- | :--- | :--- |
| **Scenario 3 · Continuous Input + Internal Representation** | Attacker submits chosen continuous post-embedding sequences $X_0$ (quantized to the target online precision) and reads the full continuous pre-Final-LN (or post-Final-RMSNorm) hidden state. | `LP01`, `LP02`, `LP03`, `LP04`, `LP06`, `LP07`, `LP12` |
| **Scenario 2 · Continuous Input + Vocabulary Logits** | Attacker submits chosen continuous post-embedding sequences $X_0$ (plus at most $O(d)$ discrete token queries when decoupling tied embeddings) and reads the full unclipped vocabulary raw logits. | `LP05`, `LP08`, `LP09`, `LP10`, `LP11` |
| **Online Model Precision (Hard Constraint)** | Every weight, quantized input, internal forward operator, and returned output of the target oracle strictly stays within IEEE-754 `FP64`, native 23-bit `FP32`, or explicit sub-`FP32` kernels (`FP16`, `BF16`, `TF32`, GPU AMP), verified by runtime dtype assertions, static AST checks, 32-bit BLAS checks, and anti-upcasting traps. | All (`LP01`–`LP12`) |
| **Offline Solver Precision (Reported Separately)** | After collecting low-precision oracle responses, offline algebra and optimization run in standard IEEE-754 `FP64` (zero `>64-bit` arithmetic across all extraction attacks; `LP03` additionally runs a 60-digit ~200-bit `decimal` control to prove sub-`FP32` collapse is 100% an online barrier). | All (`LP01`–`LP12`) |

> **Academic Safety & Scope Statement:** All attacks in this catalog require continuous post-embedding inputs and full unclipped continuous outputs (Scenarios 2 and 3). Production LLM APIs accept only discrete token IDs and return sampled tokens or truncated top-k scores, which naturally block continuous probes and high-resolution derivative sensing. These studies focus purely on theoretical identifiability and finite-precision cryptanalysis.

## Target Model Naming Convention (Real Checkpoints vs. `* style` Models)

To clearly separate parameter extraction on **real pretrained checkpoints** from experiments on **random-weight or scaled-down models**, this catalog follows the `CryptExtractNN` naming rule:

- **Exact HuggingFace Model Name (`EleutherAI/pythia-14m`, `EleutherAI/pythia-70m`, `openai-community/gpt2`)**: Used **only** when actual full or partial parameters are recovered from unmodified official pretrained weights (`LP01`, `LP02`, `LP05`, `LP07`, `LP08`, plus the real-checkpoint side of comparative studies `LP03` and `LP04`).
- **Architecture Class Name (`Pythia style`, `GPT-2 style`, `Qwen2.5 style`, `T5 style`)**: Used whenever the target uses randomly initialized weights or scaled-down dimensions matching that architecture family (`LP06`, `LP09`, `LP10`, `LP11`, `LP12`, and the random-weight controls in `LP03` and `LP04`).

## Recovery Scope & Error Metric Policy

- **Full Parameter Recovery (Within Stated Threat Model):** Complete recovery of all canonical parameters exposed under the stated interface, verified on unseen multi-length inputs (and real token embeddings or strictly unseen tied vocabulary words where applicable) with zero ground-truth leakage (`LP01` and `LP02` for the full pre-Final-LN backbone under Scenario 3; `LP06`, `LP10`, `LP11`, and `LP12` for complete synthetic/scaled-down models under Scenarios 2 and 3).
- **Partial Parameter Recovery:** Recovers a major subset of parameters or properties without achieving full functional equivalence across all input scales (`LP05` recovers the `6.44M` outer head, all `24/24` heads, and `98.1%–99.0%` of FFN neurons under 50k logits at standard scale, but leaves `~1%–2%` FFN unrecovered, `~4%` layer swaps, and high error at tiny real-token embedding scale; `LP07`, `LP08`, and `LP09` recover output heads, APE, attention heads, 12-layer head ordering, global operators, and/or outlier/local FFN neurons on `124M–355M` models).
- **Theoretical & Empirical Boundaries:** Proves formal precision scaling laws, sub-`FP32` full-vs-partial recovery thresholds, ultra-slow RoPE minimax lower bounds, and the Two-Axis Pretraining Law (`LP03`, `LP04`).
- **Strict Signed Elementwise $L_\infty$ Standard:** All real-checkpoint headline parameter bounds (`LP01`, `LP02`, `LP04`, `LP07`) use canonical gauge alignment followed by strict signed elementwise max absolute error $\max_k|\hat{\theta}_k - \theta_k|$ with **zero post-hoc ground-truth sign flips**, separating non-degenerate core weights, operational lag scores, and ultra-slow RoPE basis-split diagnostics whenever ultra-slow RoPE frequencies are present.

## Diagram Visual Legend

Every scenario report in [`scenarios/`](scenarios/) uses a compact top-to-bottom (`flowchart TB`) 3-tier Mermaid diagram matching the `CryptExtractNN` visual system:

- **Blue** — Attacker inputs, public architecture metadata, or offline recovery stages
- **Red (thick border)** — Confidential target model weights, sublayers, or subspaces
- **Amber** — Returned low-precision oracle observation interface
- **Pink (dashed border)** — Verified numerical barrier, overflow wall, or identifiability limit
- **Gray** — Unknown black-box internal components outside the recovered scope
