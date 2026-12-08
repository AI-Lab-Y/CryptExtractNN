# Low-Precision Transformer Parameter Extraction: Web-Ready Catalog & Empirical Boundaries

A structured, web-ready catalog of all **low-precision black-box Transformer parameter-extraction results, real-checkpoint recoveries, and theoretical precision/identifiability boundaries** produced across five independently audited research tracks (`1B_Pythia`, `1B-70M`, `1A_GPT2`, `1C_Qwen2.5`, and `3A_T5` — **22 / 22** consecutive independent `crypto-verifier` `ACCEPT` verdicts, **80** verified reusable primitives `P-01`–`P-80`, and **17** verified numerical barriers `B1-1`–`B1-17`).

## Catalog Navigation

| Document | Scope | What You Will Find |
| :--- | :--- | :--- |
| **[Document 1 — Attack Scenarios Index](01_attack_scenarios_index.md)** | **12 scenarios (`LP01`–`LP12`)** | One structured entry per `(architecture family + weight source + interface + online precision + recovery scope)` linking to 12 detailed Markdown reports in [`scenarios/`](scenarios/) |
| **[Website Integration Entries (`entries.json`)](entries.json)** | **12 bilingual 14-field entries** | Validated JSON array ready to append to the `CryptExtractNN` frontend showcase (`scenario-2` + `scenario-3`, `decoder-only` + `encoder-decoder`, `experiment` + `theory`) |
| **[Detailed Scenario Reports](scenarios/)** | **`LP01`–`LP12` (12 `.md` files)** | Individual self-contained paper-style introductions with 3-tier Mermaid diagrams, mathematical principles, workflows, quantitative tables, honest boundaries, and audit records |
| **[Source Code Repository](code/README.md)** | **`129` `.py` files + `3` manifests** | Clean, source-only reference codebase (`shared_tools/` + 15 audited milestone packages; byte-identical to verified runs, zero weights/logs/caches) |

## Threat-Model & Online-Precision Policy

To avoid vague "black-box" or "low-precision" claims, every report separates **interface access** (`CryptExtractNN` Scenarios 2 and 3), **online vs. offline precision**, **weight source** (real unmodified pretrained vs. synthetic random), and **evidence grade**:

| Classification | Definition | Scenarios |
| :--- | :--- | :--- |
| **Scenario 3 · Continuous Input + Internal Representation** | Attacker submits chosen continuous post-embedding sequences $X_0$ (quantized to the target online precision) and reads the full continuous pre-Final-LN (or post-Final-RMSNorm) hidden state. | `LP01`, `LP02`, `LP03`, `LP04`, `LP06`, `LP07`, `LP12` |
| **Scenario 2 · Continuous Input + Vocabulary Logits** | Attacker submits chosen continuous post-embedding sequences $X_0$ (plus at most $O(d)$ discrete token queries when decoupling tied embeddings) and reads the full unclipped vocabulary raw logits. | `LP05`, `LP08`, `LP09`, `LP10`, `LP11` |
| **Online Precision (Hard Constraint)** | Every weight, quantized input, internal forward operator, and returned output of the target oracle strictly stays within IEEE-754 `FP64`, native 23-bit `FP32`, or explicit sub-`FP32` kernels (`FP16`, `BF16`, `TF32`, GPU AMP), verified by runtime dtype assertions, static AST checks, 32-bit BLAS canaries, and negative upcasting traps. | All (`LP01`–`LP12`) |
| **Offline Solver Precision (Reported Separately)** | After collecting low-precision oracle responses, offline algebra and optimization run in standard IEEE-754 `FP64` (zero `>64-bit` arithmetic across all extraction tracks; `LP03` additionally runs a 60-digit ~200-bit `decimal` control to prove sub-`FP32` failure is 100% an online barrier). | All (`LP01`–`LP12`) |

> **Academic Safety & Scope Statement:** All attacks in this catalog require continuous post-embedding inputs and full unclipped continuous outputs (Scenarios 2 and 3). Production LLM APIs accept only discrete token IDs and return sampled tokens or truncated top-k scores, which naturally block continuous probes and high-resolution derivative sensing. These studies focus purely on theoretical identifiability and finite-precision cryptanalysis.

## Target Model Naming Convention (Real Checkpoints vs. `* style` Prototypes)

To clearly separate parameter extraction on **real pretrained checkpoints** from experiments on **random-weight or scaled-down models**, this catalog follows the `CryptExtractNN` naming convention strictly:

- **Exact HuggingFace Model Name (`EleutherAI/pythia-14m`, `EleutherAI/pythia-70m`, `openai-community/gpt2`)**: Used **only** when actual full or partial parameters are recovered from unmodified official pretrained weights (`LP01`, `LP02`, `LP05`, `LP07`, `LP08`, plus the real-checkpoint side of comparative studies `LP03` and `LP04`).
- **Architecture Family Name (`Pythia style`, `GPT-2 style`, `Qwen2.5 style`, `T5 style`)**: Used whenever the target uses randomly initialized weights or scaled-down/toy dimensions matching that architecture family (`LP06`, `LP09`, `LP10`, `LP11`, `LP12`, and the random-weight controls in `LP03` and `LP04`).

## Evidence Grades & Error Metric Policy

- **Strict `L3` (End-to-End Functional Equivalence):** Full within-interface parameter recovery verified on unseen multi-length inputs (and real token embeddings where applicable) with zero ground-truth leakage (`LP01`, `LP02`, `LP06`, `LP10`, `LP11`, `LP12`).
- **`L2+` (Full-Interface Reconstruction Bounded Below Strict `L3`):** Complete continuous-interface reconstruction with explicit quantitative diagnosis of real-weight barriers preventing strict `L3` on low-scale real tokens (`LP05`, later resolved in `LP01`).
- **`L1 / L1+ / L2` (Partial Parameter, Property & Topology Recovery):** Explicitly graded partial extraction on full-scale 124M–355M models without claiming `L3` (`LP07`, `LP08`, `LP09`).
- **Strict Signed Elementwise $L_\infty$ Standard:** All headline real-checkpoint parameter bounds (`LP01`, `LP02`, `LP04`, `LP07`) use canonical gauge alignment followed by strict signed elementwise max absolute error $\max_k|\hat{\theta}_k - \theta_k|$ with **zero post-hoc ground-truth sign flips**, organized under the Three-Tier $L_\infty$ Taxonomy (`P-72`) when ultra-slow RoPE frequencies are present.

## Diagram Visual Legend

Every scenario report in [`scenarios/`](scenarios/) uses a compact top-to-bottom (`flowchart TB`) 3-tier Mermaid diagram matching the `CryptExtractNN` visual system:

- **Blue** — Attacker inputs, public architecture metadata, or offline recovery stages
- **Red (thick border)** — Confidential target model weights, sublayers, or subspaces
- **Amber** — Returned low-precision oracle observation interface
- **Pink (dashed border)** — Verified numerical barrier, overflow wall, or identifiability limit (`B1-xx`)
- **Gray** — Unknown black-box internal components outside the recovered scope
