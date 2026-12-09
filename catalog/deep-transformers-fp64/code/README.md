# Transformer extraction benchmarks on normal architectures

How deep can each method recover a randomly generated Transformer when attention spans the residual width and the feed-forward network expands it? Both benchmarks enforce **`H_1 * d_head == d` and `d_ffn > d`** on every case. Shapes below are `(L, d, H_1, d_head, d_ffn)`. Here `H_1` counts heads per layer, `H = L * H_1` counts heads in the model, and `m = L * d_ffn` counts FFN units.

1. **Part 1 is frozen.** All 66 case–seed cells use the unmodified November 30 snapshot, provenance `ea785b9ee2a72eb7`. At width 20, Lin-Opt passed 2L in binary64 on 1/2 seeds, 6L in `dd106` on 2/2 and 6L in `mpfr113` on 1/1. R1SP v1 passed 8L in `dd106` on 2/2. Lin-Baseline recorded no passes. [Part 1 findings](#part-1--observed-depth-frontiers)
2. **Part 2 schedules R1SP v2 through 52 layers.** The ParaCloud Linux checkpoint at 19:07 Pacific on December 2, 2026 reported **58 terminal, 34 outstanding** across 50 cases and 92 cells. Terminal cells include unscored outcomes. At that checkpoint the final Part 2 manifest import was pending. [Part 2 design](#part-2--r1sp-v2-deep-scaling)

**What changes with width?** Let `ρ = d_ffn / d`. In a normal model the head count per residual coordinate is `H/d = L/d_head`, independent of the number of heads per layer. The neuron count per coordinate is `m/d = Lρ`. The Stage 2B QK dispatch condition `H ≤ d` holds through 16, 32 or 64 layers at head widths 16, 32 or 64. At head width 64, the scheduled 48L and 52L shapes have ratios 0.75 and 0.8125. Stage 2A selects its OV method separately.

In FFN Mode 1, each neuron contributes two rank-one directions to a `d × k` Jacobian. Here `k = d − d_c` is the full complement dimension and `d_c` is the anchor dimension. A wide initial fit may use fewer columns. The **ambient Mode 1 capacity** is at most `dk/2` neurons, quadratic when `k` grows proportionally to `d`. The implementation selects Mode 1 when `2m ≤ 0.62d(d−3)`. At 52L and width 256 with 1.5× expansion, this calculation establishes Mode 1 dispatch eligibility only.

At width 96, head width 16, 8L and 3.5× expansion, `H/d = 1/2` and the selector gives `k = 90`, `d_c = 6`. The 5,376 FFN directions fit within 8,640 ambient dimensions. Preliminary December 2, 2026 ParaCloud logs show binary64 pursuit stopped at 2,668/2,688 neurons on seed 1000 and 2,672/2,688 on seed 1001. Limited anchor variation is consistent with those stops. The approximation tail relative to the noise floor was unmeasured on both seeds.

At width 20, head width 10 and 16L, `H/d = 1.6` and `m = 640` (FFN Mode 2). Stage 1 raises an exception whenever its recovered count differs from `m`. After a complete fit, Stage 3 must assign 20,480 precedence bits. The December 2 ParaCloud logs show three preliminary, unscored errors pending final Part 2 manifest import. Pursuit stopped at 639/640 for `dd106` seed 1000. Stage 3 stopped at minimum distances to 1/2 of `2.139e-5` for `dd106` seed 42 and `3.322e-5` for `mpfr113` seed 42. Group A registers no `pure_f64` arm at 16L.

**Historical 80L run.** The stored shape is `(80,96,1,8,18)`: its attention width is 1/12 of the residual width, and its FFN expansion is 3/16. This leaves just 80 heads and 1,440 neurons (`H/d = 5/6`, `m/d = 15`). A normal 80L model at the same residual width 96 and head width 8 has 960 heads and more than 7,680 neurons. [Historical measurements](#historical-note--contracting-synthetic-880l-runs) · [Archive](benchmarks/results/r1sp_deep.json)

The benchmarks use continuous inputs after embedding lookup and observe final residual states. Xiaoen Lin, Ruijie Ma, Yi Chen, Hongbo Yu, Anyu Wang, and Xiaoyun Wang reported synthetic experiments through six layers. Their published Table 5 supplies the reference series below. [Cryptanalytic Extraction of Multilayer Transformers, IACR ePrint 2026/3082](https://eprint.iacr.org/2026/3082)

## Repository guide

| Path | Role |
|---|---|
| [csrc](csrc/) and [src/oracle.py](src/oracle.py) | C forward and fused-probe libraries, Python bindings, query accounting, and the blinded oracle proxy. |
| [src/model.py](src/model.py) and [src/alignment.py](src/alignment.py) | Synthetic target generator, independent NumPy binary64 forward evaluator, configurable held-out corpus, parameter alignment, and layer-agnostic topology checks. |
| [src/baseline](src/baseline/), [src/optimized](src/optimized/), and [src/r1sp](src/r1sp/) | Current method implementations. Part 1 imports the frozen implementation in `benchmarks/legacy_snapshot_nov30`. |
| [Part 1 runner](benchmarks/run_baseline_frontier.py) | S1–S4 schedule, extractor pinned to `benchmarks/legacy_snapshot_nov30`, and current evaluator. Writes a [manifest](benchmarks/results/baseline_frontier.json) and an [append-only attempt log](benchmarks/results/baseline_frontier_attempts.jsonl). |
| [Part 2 runner](benchmarks/run_deep_scaling.py) | R1SP v2 schedule, isolated workers, and provenance-filtered summaries. The [saved manifest](benchmarks/results/normal_deep_scaling.json) and [attempt log](benchmarks/results/normal_deep_attempts.jsonl) carry their own revision identifiers. |
| [R1SP comparison](benchmarks/run_r1sp_comparison.py), [Lin comparison](benchmarks/run_comparison.py), and [extensions](benchmarks/run_extensions.py) | Supporting Table 5 runs, normal-width and stage-specific experiments, Lin-Opt extensions, and [Appendix C rank witnesses](src/appendix_c.py). |
| [tests/test_all.py](tests/test_all.py) and [tests/test_r1sp.py](tests/test_r1sp.py) | Oracle, algebra, solver, evaluator, and end-to-end checks. |

## Build and run

From the checkout root, use a Python environment with NumPy and SciPy. To create a fresh environment, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy
```

**macOS.** The build uses Clang, Apple's Accelerate framework, and the Homebrew include and library directories under `/opt/homebrew`. It builds `libtransformer_oracle.dylib` and `libfast_oracle.dylib` in `csrc/`.

```bash
brew install mpfr gmp
bash csrc/build.sh
```

**Linux.** The build uses GCC targeting `x86-64-v3` with FMA. When `MKLROOT/include/mkl_cblas.h` exists it links MKL LP64, **sequential** MKL, and MKL core. Otherwise it links OpenBLAS. The main oracle requires MPFR and GMP. Set `MPFR_PREFIX` for a local installation with `include/mpfr.h` and `lib/`, or install the system development headers and libraries. Set the paths below to the installed prefixes if overriding the script's cluster defaults.

```bash
MKLROOT=/path/to/oneapi/mkl/latest MPFR_PREFIX=/path/to/mpfr bash csrc/build.sh
```

The main Linux output is `csrc/libtransformer_oracle.so`. The script also attempts the optional `libfast_oracle.so`. Both platform branches compile the main oracle with `-fno-fast-math -ffp-contract=off` to preserve the double-double error transforms. [Build script](csrc/build.sh)

**Test inventory.** The first command runs 11 `unittest` methods covering the oracle, finite-field algebra, extraction, extensions, and evaluator controls. The second invokes the 11 functions in the R1SP script's test list, including the factorized ordering operator and a normal 8L case. That is **11 + 11 = 22** checks in the source inventory.

```bash
python -m unittest discover -s tests -p test_all.py -v
python tests/test_r1sp.py
```

**Benchmark selectors.** Part 1 requires the pre-overhaul snapshot from `practical-llm-extraction` pinned at `benchmarks/legacy_snapshot_nov30`, including its frozen `src/` and `csrc/libtransformer_oracle.dylib`. Building this checkout supplies the current oracle for Part 2. Use `--series` for S1–S4 and `--group` for A–D. Both accept `all`, space-separated `--cases` and `--seeds`, and `--rebuild-summary` to regenerate the manifest without running extraction. Explicit case IDs take precedence over the series or group selector.

```bash
python benchmarks/run_baseline_frontier.py --series S1
python benchmarks/run_baseline_frontier.py --cases S1_linopt_6L_dd106 --seeds 42 1000
python benchmarks/run_deep_scaling.py --group D
python benchmarks/run_deep_scaling.py --cases B_8L_d128_2x --seeds 1000
```

**ParaCloud / SLURM.** Each Part 2 task can write a single case–seed result atomically with `--worker-out`. Set `TX_ORACLE_THREADS` to the allocated oracle threads per task (default 12). Part 1's frozen extractor uses 12 threads. After the workers finish, run `--ingest-dir` once per batch from the matching build on the cluster. It appends every `*.json` in the directory to the attempt log and rebuilds the summary. Re-ingesting the same directory appends those records again.

```bash
TX_ORACLE_THREADS=12 python benchmarks/run_deep_scaling.py --worker C_52L_d256_dh64_1p5x 1000 \
  --worker-out worker-results/C_52L_d256_dh64_1p5x_seed1000.json
python benchmarks/run_deep_scaling.py --ingest-dir worker-results
```

The supporting suites can be run independently.

```bash
python benchmarks/run_r1sp_comparison.py --only table5
python benchmarks/run_r1sp_comparison.py --only beyond
python benchmarks/run_comparison.py
python benchmarks/run_extensions.py
```

## Methods and precision

| Method | Components used in these experiments |
|---|---|
| Lin-Baseline | Local implementation of cubic FFN recovery, quartic prolongation, attention recovery, and all-pairs layer ordering. Stage 3 can stream normal equations or apply matrix-free LSQR. The Part 1 baseline has no polish. |
| Lin-Opt | Sparse cubic probes, single-set FFN recovery, optional quintic prolongation, and attention-first recovery. The even part of the ordering response reduces the unknowns to `H * m`. Stage 3 reuses cached antipodal pairs if available and queries any shortfall. Lin-Opt also owns the final RMSNorm, logits, and additive-bias experiments. |
| R1SP v1 | Frozen Rank-1 Differential Subspace Pursuit. Mode 1 uses first-order Jacobians. Mode 2 uses second-order Hessians and a first-order solve. Part 1 runs the legacy attention dispatch, FFN recovery, ordering, and specified polish budget. |
| R1SP v2 | Bias-free residual-body pipeline with optional grouped-query attention. It estimates attention before the FFN and can refine the FFN in Stage 1.5. Stage 2.5 (`src/r1sp/joint_g0.py`) then refits all heads and neurons together before ordering. It is on by default (`TX_STAGE25=0` turns it off) and skips models whose estimated memory exceeds `TX_STAGE25_MAX_GB` (default 4). Part 2 results recorded under source `6e42fb322a4a21b3` predate it. The QK route depends on geometry. For known RoPE, `H ≤ d` uses the deep QK solver, `H > d` with `d_head < d` uses polarized second-order probes, and the full-head-width branch uses complexified RoPE. The worker records the actual methods used. |

Each precision label describes the **oracle arithmetic**. The fused high-precision probes return binary64 values to the numerical solver. The C code computes interpolation weights using 160-bit MPFR arithmetic. [C implementation](csrc/transformer_oracle.c)

| Comparison | Oracle mode | Arithmetic |
|---|---|---|
| 64-bit | `pure_f64` | IEEE binary64 forward and probe accumulation, with a 53-bit significand. |
| 128-bit comparison | `dd106` | A pair of binary64 values implements double-double arithmetic, giving about 106 significand bits. |
| 128-bit comparison | `mpfr113` | GNU MPFR with 113 significand bits and its standard exponent range. The IEEE binary128 label in the Table 5 reference belongs to the published paper. |

## Evaluation protocol

Both frontiers use the same **strict pass rule**. Before and after polish, the independent, layer-agnostic verifier must find exact head and FFN layer assignments and ordering bits, with unambiguous matches. The maximum pre-polish distance of an ordering coefficient from its nearest binary value, `bin_dev`, must be **≤ 0.01**. Both post-polish **`E_out ≤ 1e-5`** and **`E_param ≤ 1e-5`** must hold. For the unpolished baseline the pre- and post-model coincide. [Topology and error definitions](src/alignment.py)

`E_out` is the maximum absolute output-coordinate error over all tokens in all held-out sequences. `E_param` is the maximum identifiable parameter error after alignment under the model's function-preserving symmetries. For the strict runs, sequence lengths span 1–11 and token input scales span 0.17–6.

| Experiment | Test sequences per scored case | What is evaluated |
|---|---:|---|
| Part 1, frozen methods | 1,220 | Current evaluator scores the same sealed corpus before and after polish. Solver seed 777, evaluation seed 99999, target seeds per schedule. Extraction timeout excludes evaluation. |
| Part 2, R1SP v2 | 1,220 | Same seeds and sealed pre/post protocol. The solver sees a `BlindedOracleProxy` with a query interface and configuration. |
| Local R1SP Table 5 and normal Beyond-Lin models | 1,220 | Same held-out corpus pre/post and separate topology checks. Solver seed 100 and evaluation seed 99999. |
| Local Lin comparison and seven Lin-Opt extensions | 1,220 | The runners evaluate the recovered model. The published Table 5 reference retains the paper's own measurements. |
| Known-layer peeling | 1,220 | Peeled 2L pre-polish and reassembled 3L post-polish models on a common corpus. |
| Standalone normal 8L R1SP test | 200 | Target seed 116, solver seed 100, no polish. Checks topology, `E_out < 1e-4`, attention error `< 1e-4`, and FFN error `< 1e-5`. |
| Archived contracting 8–80L series | 30–100 across the series | The historical driver specifies 30 sequences at 80L, target seed 180 and solver seed 100. Test counts and independent topology verdicts are absent from the archive. |
| Isolated FFN noise and finite-field checks | — | One-to-one FFN matching or exact modular ranks. Neither produces a sequence-based `E_out`. |

## Part 1 — Observed depth frontiers

The S1 comparison holds `(d, H_1, d_head, d_ffn) = (20, 2, 10, 40)` fixed. R1SP v1 also runs on S2 `(64, 4, 16, 96)`, S3 `(128, 4, 32, 256)`, and S4 `(128, 8, 16, 256)`. Each entry below gives **passing seeds / scheduled seeds at each listed depth**. S1 uses seeds 42 and 1000 in that order. S2–S4 use 1000 and then 1001 where scheduled. A dash denotes an unscheduled comparison. [Case definitions and budgets](benchmarks/run_baseline_frontier.py) · [Per-seed results](benchmarks/results/baseline_frontier.json)

**Frozen result.** Of 66 terminal cells, 10 passed, 27 returned scored failures, 21 timed out, seven returned errors, and one was structurally infeasible. No cell was pending or interrupted. The **any-seed frontier** is the deepest scheduled depth with at least one strict pass. The **all-seed frontier** requires all registered seeds at that depth to pass.

| Frozen series | Binary64 | Double-double (`dd106`) | MPFR (`mpfr113`) |
|---|---|---|---|
| S1 Lin-Baseline | Both seeds errored at each of 2/4/6L | All 4/6/8/10L runs timed out. At 12L the cubic method requires 480 units but has capacity 418. | 6L timed out |
| S1 Lin-Opt | At 2L only seed 42 passed (1/2). Both seeds failed at 4L and 6L. No all-seed frontier. | 4L and 6L passed 2/2 each. The single seeds at 8L and 10L failed. 12L timed out. | 6L passed 1/1 |
| S1 R1SP v1 | 0/10 across 4/6/8/10/12L, all scored | 6L and 8L passed 2/2 each. At 10L both failed with exact topology. At 12L both timed out. At 14L topology was wrong. | 10L failed on binary deviation (0.0441). 12L timed out. |
| S2 R1SP v1 | 0/2 passed at each of 4L and 8L. 10L and 12L timed out. | 0/1 passed at each of 4L and 8L. 12L recovered 992/1,152 neurons and exited before scoring. | Unscheduled |
| S3 and S4 R1SP v1 | Every scheduled run timed out | Every scheduled run timed out | Unscheduled |

S1 Lin-Opt at 8L in `dd106` retained exact topology, with `E_out = 3.34e-4` and `E_param = 1.40e-4`. At 10L its topology was wrong and `E_out = 787`. For v1 the two 10L `dd106` fits had binary deviations of 0.043 and 0.120, and output errors of 1.26e-5 to 2.05e-5. All eight S3/S4 timeouts leave accuracy **UNMEASURED**. [Frozen cell records](benchmarks/results/baseline_frontier.json)

<details>
<summary>Frozen Part 1 results by depth and precision</summary>

<!-- DATA_MARKER:PART1_BEGIN -->

**Any-seed frontier at 2026-12-03T02:01:12Z.** Deepest depth at which at least one registered seed passes, by series, method, and precision (k/n passing at that depth) — S1 Lin-Opt `pure_f64` 2L (1/2); S1 Lin-Opt `dd106` 6L (2/2); S1 Lin-Opt `mpfr113` 6L (1/1); S1 R1SP v1 `dd106` 8L (2/2). Across 66 cells — 10 PASS, 27 FAIL, 7 ERROR, 21 TIMEOUT, 1 INFEASIBLE. Manifest SHA-256 `9289d35728f6c78482fccdfbdc410a1efb4eabe1eb92da72c0e651ace94b5d3f`, run fingerprint `ea785b9ee2a72eb7`.

| Series and method | 64-bit · `pure_f64` | 128-bit comparison · `dd106` | 128-bit comparison · `mpfr113` | Cells |
| --- | ---: | ---: | ---: | ---: |
| S1 · Lin-Baseline | 2L · 0/2 (error)<br>4L · 0/2 (error)<br>6L · 0/2 (error) | 4L · 0/2 (timeout)<br>6L · 0/2 (timeout)<br>8L · 0/1 (timeout)<br>10L · 0/1 (timeout)<br>12L · 0/1 (infeasible) | 6L · 0/1 (timeout) | 14 |
| S1 · Lin-Opt | 2L · 1/2 (42 pass, 1000 fail)<br>4L · 0/2 (fail)<br>6L · 0/2 (fail) | 4L · 2/2<br>6L · 2/2<br>8L · 0/1 (fail)<br>10L · 0/1 (fail)<br>12L · 0/1 (timeout) | 6L · 1/1 | 14 |
| S1 · R1SP v1 | 4L · 0/2 (fail)<br>6L · 0/2 (fail)<br>8L · 0/2 (fail)<br>10L · 0/2 (fail)<br>12L · 0/2 (fail) | 6L · 2/2<br>8L · 2/2<br>10L · 0/2 (fail)<br>12L · 0/2 (timeout)<br>14L · 0/1 (fail) | 10L · 0/1 (fail)<br>12L · 0/1 (timeout) | 21 |
| S2 · R1SP v1 | 4L · 0/2 (fail)<br>8L · 0/2 (fail)<br>10L · 0/1 (timeout)<br>12L · 0/1 (timeout) | 4L · 0/1 (fail)<br>8L · 0/1 (fail)<br>12L · 0/1 (error) | — | 9 |
| S3 · R1SP v1 | 4L · 0/1 (timeout)<br>8L · 0/1 (timeout) | 4L · 0/1 (timeout)<br>8L · 0/1 (timeout) | — | 4 |
| S4 · R1SP v1 | 8L · 0/1 (timeout)<br>12L · 0/1 (timeout)<br>16L · 0/1 (timeout) | 8L · 0/1 (timeout) | — | 4 |

For S1 Lin-Opt 8L `dd106`, seed 42, the pre/post topology verdicts were Y/Y. Post-polish `E_out` was 3.34e-4 and `E_param` was 1.40e-4. The strict verdict was FAIL.

<!-- DATA_MARKER:PART1_END -->

</details>

A passing depth establishes a lower bound for that shape, precision, seed set, and budget. Only scored cells support accuracy conclusions. Timeout, error, crash, infeasible, pending, and interrupted are unscored statuses. The manifest takes the latest attempt for each case and seed under the matching provenance. [Attempt history](benchmarks/results/baseline_frontier_attempts.jsonl)

## Part 2 — R1SP v2 deep scaling

The older local manifest records zero completed among 78 expected cells under `5b17680d2b9c6b92`. In the current registry, a pending dot (·) means “no matching result imported into this edition.” The manuscript’s per-seed appendix lists the target seeds. Its Group A–D tables aggregate counts, and Group D also reports worst errors over scored seeds.

Every row satisfies **`H_1 * d_head == d` and `d_ffn > d`**. Group A continues the narrow Mode 2 series across precisions. Group B varies depth at fixed width and FFN expansion. Group D varies head width at matched depth, residual width, and FFN width. Group C schedules the highest depths in distinct width families. [Current schedule and per-case polish budgets](benchmarks/run_deep_scaling.py)

<details>
<summary>Part 2 registry and imported results</summary>

<!-- DATA_MARKER:PART2_BEGIN -->

**Current schedule at 2026-12-02T09:35:58Z.** 0/92 cells scored in this edition. Part 2 manifest import pending. Source [run_deep_scaling.py](benchmarks/run_deep_scaling.py), SHA-256 `9efb60ae06e5f6fee9c4b6e2e4a00b83645860001c24112f86dfae94a670fdbb`. The current schedule has no matching run records. A dot in the numerator means no matching result imported into this edition. The checked local build has fingerprint `4d8262e95697594d`.

| Group and geometry `(d, H_1, d_head, d_ffn)` | `pure_f64` | `dd106` | `mpfr113` | Cases | Scored / cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| A · (20, 2, 10, 40) | 6L ·/3<br>8L ·/3<br>10L ·/3<br>12L ·/3<br>14L ·/2 | 6L ·/2<br>8L ·/2<br>10L ·/2<br>12L ·/2<br>14L ·/2<br>16L ·/2<br>18L ·/2 | 12L ·/2<br>16L ·/1 | 14 | 0/31 |
| B · (64, 4, 16, 96) | 4L ·/3<br>8L ·/3<br>12L ·/3<br>16L ·/2 | 16L ·/1 | — | 5 | 0/12 |
| B · (96, 6, 16, 192) | 4L ·/2<br>8L ·/2<br>12L ·/2 | — | — | 3 | 0/6 |
| B · (96, 6, 16, 256) | 4L ·/2<br>8L ·/2 | — | — | 2 | 0/4 |
| B · (96, 6, 16, 336) | 4L ·/2<br>8L ·/2 | — | — | 2 | 0/4 |
| B · (128, 4, 32, 256) | 16L ·/2 | — | — | 1 | 0/2 |
| B · (128, 8, 16, 256) | 8L ·/2<br>12L ·/2<br>16L ·/2<br>20L ·/1 | 8L ·/1<br>12L ·/1<br>16L ·/1<br>20L ·/1 | — | 8 | 0/11 |
| D · (128, 1, 128, 256) | 8L ·/2 | — | — | 1 | 0/2 |
| D · (128, 2, 64, 256) | 8L ·/2 | — | — | 1 | 0/2 |
| D · (128, 4, 32, 256) | 8L ·/2 | — | — | 1 | 0/2 |
| D · (128, 8, 16, 256) | 8L ·/2 | — | — | 1 | 0/2 |
| C · (192, 6, 32, 288) | 16L ·/2<br>24L ·/2<br>32L ·/1 | 16L ·/1 | — | 4 | 0/6 |
| C · (192, 6, 32, 384) | 16L ·/2 | — | — | 1 | 0/2 |
| C · (256, 4, 64, 384) | 24L ·/1<br>32L ·/1<br>40L ·/1<br>48L ·/1<br>52L ·/1 | — | — | 5 | 0/5 |
| C · (256, 4, 64, 512) | 32L ·/1 | — | — | 1 | 0/1 |
| **Total** |  |  |  | **50** | **0/92** |

Group totals — A 14 cases / 31 cells, B 21 cases / 39 cells, D 4 cases / 8 cells, C 11 cases / 14 cells.

<!-- DATA_MARKER:PART2_END -->

</details>

For A, the result fields `ffn_mode` and `s15_triggered` identify which FFN mode ran and whether Stage 1.5 activated. D pairs `(H_1, d_head) = (8,16), (4,32), (2,64), (1,128)` at 8L. Its first geometry and both seeds overlap the B control. Read `qk_method` and `rope_mode` together. Only `rope_mode = recursive_himl` records a recursive HIML-RoPE run. The worker also records the ordering solver, polish report, stage queries, extraction time, evaluation time, and RSS.

## Supporting experiments

### Table 5 comparison on seven normal architectures

The paper values below come from Lin et al.'s Table 5. The local Lin-Opt and R1SP series are joined by the full five-element architecture. Local runs use target seed 42 and solver seed 100. The R1SP comparison uses evaluation seed 99999. Its polish budgets (outer/CG iterations) at 2–3L, 4L, and 5–6L are respectively `400/60, 250/60, 160/45` for `dd106` and `800/60, 600/80, 800/80` for `pure_f64`. The S1 frontier has its own solver seed and budgets. On Linux AVX2, **14/14** R1SP v2 arms have exact topology and **13/14** pass strictly. At `(3,12,2,6,18)`, `pure_f64` gives `E_out = 3.54e-7` and `E_param = 1.0403e-5 > 1e-5`, a scored FAIL. At `(6,20,2,10,40)`, the post-polish error pairs are (1.66051e-6, 2.44557e-6) in `dd106` and (1.40649e-7, 1.58829e-6) in `pure_f64`. [Published reference](https://eprint.iacr.org/2026/3082) · [Lin comparison data](benchmarks/results/comparison.json) · [R1SP comparison data](benchmarks/results/r1sp_comparison.json)

<details>
<summary>Table 5 measurements by shape and precision</summary>

<!-- DATA_MARKER:TABLE5_BEGIN -->

The paper-to-R1SP query ratio across the seven `dd106` rows ranges from **8.53× to 46.97×**. Both topology checks passed in 14/14 R1SP arms. Strict PASS: **13/14**. M1 and M2 denote the recorded FFN modes.

| Architecture | Method and arithmetic | Time (s) | Queries | Paper queries / row | `E_out` | `E_param` | Peak RSS (MiB) | Strict verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(2, 12, 3, 4, 16)` | Lin et al. (IEEE binary128) | 24.67 | 668,376 | 1.00× | 5.29e-9 | 3.51e-9 | — | — |
| `(2, 12, 3, 4, 16)` | Lin-Opt · `dd106` | 4.89 | 65,415 | 10.22× | 2.73e-11 | 1.14e-10 | 95.9 | — |
| `(2, 12, 3, 4, 16)` | R1SP · `dd106` · M1 | 4.62 | 18,516 | 36.10× | 5.69e-11 | 1.74e-10 | 84.3 | **PASS** |
| `(2, 12, 3, 4, 16)` | R1SP · `pure_f64` · M1 | 5.99 | 37,560 | 17.79× | 4.19e-8 | 1.95e-7 | 84.4 | **PASS** |
| `(2, 16, 2, 8, 24)` | Lin et al. (IEEE binary128) | 72.91 | 1,311,552 | 1.00× | 4.52e-8 | 1.18e-8 | — | — |
| `(2, 16, 2, 8, 24)` | Lin-Opt · `dd106` | 7.54 | 98,849 | 13.27× | 2.56e-11 | 3.79e-10 | 117.2 | — |
| `(2, 16, 2, 8, 24)` | R1SP · `dd106` · M1 | 5.95 | 27,923 | 46.97× | 8.67e-11 | 1.26e-9 | 92.6 | **PASS** |
| `(2, 16, 2, 8, 24)` | R1SP · `pure_f64` · M1 | 8.86 | 52,571 | 24.95× | 1.04e-7 | 1.77e-6 | 112.6 | **PASS** |
| `(3, 12, 2, 6, 18)` | Lin et al. (IEEE binary128) | 51.00 | 944,376 | 1.00× | 1.94e-8 | 3.95e-9 | — | — |
| `(3, 12, 2, 6, 18)` | Lin-Opt · `dd106` | 8.81 | 112,384 | 8.40× | 5.59e-10 | 9.86e-10 | 108.3 | — |
| `(3, 12, 2, 6, 18)` | R1SP · `dd106` · M2 | 9.10 | 77,083 | 12.25× | 8.11e-8 | 4.32e-7 | 91.5 | **PASS** |
| `(3, 12, 2, 6, 18)` | R1SP · `pure_f64` · M2 | 11.45 | 167,815 | 5.63× | 3.54e-7 | 1.04e-5 | 91.8 | **FAIL** |
| `(3, 12, 3, 4, 16)` | Lin et al. (IEEE binary128) | 52.31 | 929,112 | 1.00× | 4.36e-8 | 1.47e-8 | — | — |
| `(3, 12, 3, 4, 16)` | Lin-Opt · `dd106` | 9.95 | 97,246 | 9.55× | 1.84e-10 | 5.92e-10 | 106.8 | — |
| `(3, 12, 3, 4, 16)` | R1SP · `dd106` · M2 | 9.95 | 65,415 | 14.20× | 7.70e-9 | 1.56e-8 | 91.3 | **PASS** |
| `(3, 12, 3, 4, 16)` | R1SP · `pure_f64` · M2 | 11.90 | 144,279 | 6.44× | 3.27e-7 | 2.39e-6 | 91.2 | **PASS** |
| `(4, 16, 2, 8, 24)` | Lin et al. (IEEE binary128) | 188.89 | 1,645,002 | 1.00× | 1.46e-8 | 1.56e-8 | — | — |
| `(4, 16, 2, 8, 24)` | Lin-Opt · `dd106` | 20.48 | 228,345 | 7.20× | 2.76e-8 | 7.82e-8 | 189.6 | — |
| `(4, 16, 2, 8, 24)` | R1SP · `dd106` · M2 | 23.71 | 156,670 | 10.50× | 4.40e-8 | 9.74e-8 | 125.6 | **PASS** |
| `(4, 16, 2, 8, 24)` | R1SP · `pure_f64` · M2 | 35.34 | 332,062 | 4.95× | 1.56e-7 | 2.01e-6 | 127.6 | **PASS** |
| `(5, 20, 2, 10, 32)` | Lin et al. (IEEE binary128) | 609.10 | 2,738,850 | 1.00× | 5.51e-7 | 3.50e-7 | — | — |
| `(5, 20, 2, 10, 32)` | Lin-Opt · `dd106` | 45.85 | 454,786 | 6.02× | 7.75e-5 | 6.04e-5 | 392.0 | — |
| `(5, 20, 2, 10, 32)` | R1SP · `dd106` · M2 | 88.20 | 300,263 | 9.12× | 6.74e-7 | 1.75e-6 | 199.4 | **PASS** |
| `(5, 20, 2, 10, 32)` | R1SP · `pure_f64` · M2 | 256.98 | 626,819 | 4.37× | 7.65e-8 | 6.62e-7 | 209.7 | **PASS** |
| `(6, 20, 2, 10, 40)` | Lin et al. (IEEE binary128) | 1510.81 | 4,994,322 | 1.00× | 2.39e-5 | 2.16e-4 | — | — |
| `(6, 20, 2, 10, 40)` | Lin-Opt · `dd106` | 88.98 | 906,330 | 5.51× | 2.14e-6 | 1.30e-6 | 835.0 | — |
| `(6, 20, 2, 10, 40)` | R1SP · `dd106` · M2 | 148.44 | 585,452 | 8.53× | 1.66e-6 | 2.45e-6 | 316.4 | **PASS** |
| `(6, 20, 2, 10, 40)` | R1SP · `pure_f64` · M2 | 361.85 | 1,211,864 | 4.12× | 1.41e-7 | 1.59e-6 | 344.3 | **PASS** |

`(3, 12, 2, 6, 18)` `pure_f64` **FAIL** (`E_param=1.04e-5 > 1e-5`).

<!-- DATA_MARKER:TABLE5_END -->

</details>

### Normal Beyond-Lin models

All six Linux AVX2 cases passed the strict gate. These four wide SwiGLU and two GeGLU cases have `d_ffn = 1.5d`. Each uses `pure_f64`, a blinded residual oracle, and polish with an outer/CG budget of `450/60`. Target seeds are 50–55 in table order. [Beyond-Lin records](benchmarks/results/r1sp_beyond.json) · [Worker](benchmarks/run_r1sp_comparison.py)

<details>
<summary>Beyond-Lin measurements</summary>

<!-- DATA_MARKER:BEYOND_BEGIN -->

6/6 rows record exact topology. RSS covers the worker through evaluation.

| Architecture | Activation and FFN mode | Time (s) | Queries | Pre `E_out` | Post `E_out` | Post `E_param` | Peak RSS (MiB) | Strict verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(2, 32, 4, 8, 48)` | SwiGLU · M1 | 135.87 | 206,686 | 5.06e-6 | 2.84e-8 | 2.56e-7 | 193.9 | **PASS** |
| `(4, 32, 4, 8, 48)` | SwiGLU · M1 | 201.43 | 325,316 | 2.12e-5 | 1.43e-7 | 6.63e-7 | 370.4 | **PASS** |
| `(2, 48, 4, 12, 72)` | SwiGLU · M1 | 180.75 | 232,737 | 6.90e-6 | 4.01e-8 | 7.13e-7 | 638.7 | **PASS** |
| `(2, 64, 4, 16, 96)` | SwiGLU · M1 | 232.85 | 334,268 | 9.67e-6 | 1.20e-7 | 1.84e-6 | 1495.9 | **PASS** |
| `(2, 16, 2, 8, 24)` | GeGLU · M1 | 6.30 | 52,571 | 8.49e-6 | 3.16e-8 | 2.22e-7 | 112.2 | **PASS** |
| `(3, 12, 2, 6, 18)` | GeGLU · M2 | 7.89 | 167,815 | 2.18e-5 | 2.42e-7 | 4.83e-6 | 91.1 | **PASS** |

<!-- DATA_MARKER:BEYOND_END -->

</details>

### Isolated FFN noise experiment

On `(2, 16, 2, 8, 24)` the worker supplies the **exact aggregate attention matrix** `M_OV` to R1SP Stage 1. For each method it matches 48 FFN units one-to-one by down-direction cosine distance, then reports the direction and relative gate errors of those matches. The FP32 condition rounds the output of a binary64 forward pass to IEEE binary32. Across 48 matches, the Linux FP32 row gives R1SP median and maximum gate errors of 0.00869611 and 0.0498319, maximum down error 0.0265831, and singular-value gap 2.33 on 46,161 calls. Lin-Opt used 65,928 calls with maximum gate error 5.09319e7. This experiment measures FFN matching only. [Noise worker](benchmarks/run_r1sp_comparison.py) · [Raw statistics](benchmarks/results/r1sp_beyond.json)

<details>
<summary>Noise ablation measurements</summary>

<!-- DATA_MARKER:BEYOND_NOISE_BEGIN -->

| Output perturbation | R1SP queries | R1SP max down | R1SP median gate | R1SP max gate | Lin-Opt queries | Lin-Opt max gate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian 1e-9 | 61,548 | 1.20e-4 | 3.49e-5 | 1.55e-4 | 87,904 | 3.47e6 |
| Gaussian 1e-8 | 46,161 | 4.84e-4 | 1.49e-4 | 7.96e-4 | 65,928 | 7.72e5 |
| Gaussian 1e-7 | 46,161 | 1.85e-3 | 4.45e-4 | 2.56e-3 | 65,928 | 4.80e5 |
| Gaussian 1e-6 | 46,161 | 1.51e-2 | 4.69e-3 | 1.81e-2 | 65,928 | 3.49e5 |
| FP32-rounded f64 output | 46,161 | 2.66e-2 | 8.70e-3 | 4.98e-2 | 65,928 | 5.09e7 |

<!-- DATA_MARKER:BEYOND_NOISE_END -->

</details>

### Known-layer peeling

For `(3, 12, 2, 6, 18)`, the worker receives the exact bottom or top layer. It inverts that layer offline, extracts the remaining two layers, reinserts the known layer, and polishes the reassembled model. Both Linux runs used zero extra inversion calls and 100,428 calls for inner 2L extraction. The bottom/top inversion residuals were 8.37e-16 and 7.46e-16. After reassembly and polish, the corresponding 3L output/parameter errors were (7.42e-9, 3.27e-7) and (4.69e-7, 3.80e-6). The archive omits a separate full-polish query count. [Peeling records](benchmarks/results/r1sp_beyond.json)

<details>
<summary>Known-layer peeling measurements</summary>

<!-- DATA_MARKER:BEYOND_PEELING_BEGIN -->

| Known layer | Inversion queries | Max inversion residual | Peeled 2L queries | Pre 2L `E_out` | Post 3L `E_out` | Post 3L `E_param` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bottom | 0 | 8.37e-16 | 100,428 | 4.77e-7 | 7.42e-9 | 3.27e-7 |
| top | 0 | 7.46e-16 | 100,428 | 1.19e-5 | 4.69e-7 | 3.80e-6 |

<!-- DATA_MARKER:BEYOND_PEELING_END -->

</details>

## Historical note — contracting synthetic 8–80L runs

The archive contains eight records at seven geometries from 8L through 80L. The historical driver also configured 96L, which has no archived record. Its 80L model had **660,480 parameters** with `(L, d, H_1, d_head, d_ffn) = (80, 96, 1, 8, 18)`. Without polish, it took **274.67 s and 6,302,190 queries**, reached **2,229.6 MiB** process peak RSS, and recorded `bin_dev = 0.04869`. Its output, parameter, and binary-deviation errors exceed the strict thresholds. The historical driver specifies 30–100 test sequences across the archived depths, including 30 at 80L with target seed 180 and solver seed 100. The archive provides neither per-row test counts nor an independent topology result. Its strict status is **unaudited**. [Eight archived records](benchmarks/results/r1sp_deep.json)

| Architecture | Oracle | Params | Time (s) | Queries | `bin_dev` | `E_out` | `E_attn` / `E_ffn` | Process RSS (MiB) | `n_test` | Topology audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `(8, 32, 2, 8, 30)` | `dd106` | 39,424 | 13.57 | 194,022 | 1.93e-5 | 4.18e-5 | 1.17e-5 / 7.95e-7 | 669.8 | Unrecorded | Unaudited |
| `(8, 32, 2, 8, 30)` | `pure_f64` | 39,424 | 2.66 | 364,314 | 1.02e-4 | 8.87e-5 | 6.01e-5 / 3.07e-6 | 669.8 | Unrecorded | Unaudited |
| `(16, 48, 2, 8, 32)` | `pure_f64` | 122,880 | 15.03 | 1,125,882 | 3.92e-2 | 1.46e-4 | 3.92e-5 / 2.08e-6 | 416.7 | Unrecorded | Unaudited |
| `(24, 56, 2, 8, 32)` | `pure_f64` | 215,040 | 44.72 | 1,929,336 | 8.55e-2 | 3.07e-4 | 6.71e-5 / 4.09e-6 | 758.8 | Unrecorded | Unaudited |
| `(32, 68, 2, 8, 32)` | `pure_f64` | 348,160 | 91.81 | 3,123,642 | 7.36e-2 | 4.21e-4 | 5.79e-5 / 2.45e-6 | 1,220.7 | Unrecorded | Unaudited |
| `(48, 80, 1, 8, 24)` | `pure_f64` | 399,360 | 105.50 | 4,152,708 | 4.64e-2 | 3.68e-4 | 4.05e-5 / 1.27e-5 | 1,530.0 | Unrecorded | Unaudited |
| `(64, 88, 1, 8, 20)` | `pure_f64` | 518,144 | 168.45 | 5,141,010 | 5.69e-2 | 5.29e-4 | 5.81e-5 / 7.92e-6 | 2,114.5 | Unrecorded | Unaudited |
| `(80, 96, 1, 8, 18)` | `pure_f64` | 660,480 | 274.67 | 6,302,190 | 4.87e-2 | 1.36e-3 | 9.99e-5 / 2.40e-5 | 2,229.6 | Unrecorded | Unaudited |

## Lin-Opt extensions

These seven configurations use the optimized pipeline, with polish and `n_test = 1,220`. The output and parameter errors are legacy-evaluator measurements. The final row is a small **Lin-Opt `mpfr113` control** with a 113-bit MPFR oracle. Each RSS value is the isolated extension worker's high-water mark at extraction completion. [Configurations and evaluator call](benchmarks/run_extensions.py) · [Measurement records](benchmarks/results/extensions.json)

| Configuration | Oracle | Time (s) | Queries | `E_out` | `E_param` | RSS (MiB) | Additional measurement or condition |
|---|---|---:|---:|---:|---:|---:|---|
| Full head width, unknown RoPE and gains · `d_head = d = 8` | `dd106` | 9.00 | 230,346 | 1.15e-11 | 2.86e-11 | 96.5 | RoPE error 1.86e-13 |
| `(2, 8, 5, 6, 12)` · `H = 10`, `2 d_head = 12` | `dd106` | 42.49 | 241,506 | 3.95e-8 | 1.36e-6 | 99.8 | H > d and 2 d_head > d + 1 |
| `(2, 7, 5, 6, 12)` · `H = 10`, `2 d_head = 12`, `m = 24` | `dd106` | 38.67 | 284,778 | 4.36e-7 | 7.70e-6 | 103.0 | Also exceeds cubic capacity 10 at k = 5 |
| Final RMSNorm, learned gain and logits · vocabulary 24 | `dd106` | 5.98 | 182,400 | 1.52e-9 | 5.52e-9 | 85.7 | Unembedding error 7.50e-12 |
| GQA and gains · 4 query heads and 2 KV heads per layer | `dd106` | 9.32 | 43,867 | 2.81e-11 | 1.15e-10 | 90.2 | heads grouped using two supplied KV groups per layer |
| Additive biases on all seven projections | `dd106` | 7.26 | 84,792 | 9.10e-6 | 1.47e-5 | 86.6 | — |
| MPFR control on `(2, 12, 3, 4, 16)` | `mpfr113` | 6.50 | 63,327 | 1.06e-10 | 2.88e-10 | 93.7 | Target seed 42, solver seed 100 |

## Finite-field capacity witnesses

For projection dimension `k` let `D_j(k) = binom(k+j−1, j)`. The displayed quintic-to-sextic bound applies in the saturated regime. The `k = 3, m = 2` witness is **unsaturated** and realizes `dim W₆ = 5` under the separate unsaturated bound. The columns headed `dim W` report the observed boundary at `m_max` and the control at `m_max + 1`, in that order. Cubic witnesses use **GF(1009)** through `k = 12`. Quintic witnesses use **GF(65521)** through `k = 7`. For `k = 8..12` the quintic column gives calculated counts only, so sharpness remains unverified there. At `k = 12` the bound is `1,625 / 130 = 12.5×` the cubic count. [Formula](src/baseline/poly_utils.py) · [Rank-test implementation](src/appendix_c.py) · [Saved boundary and control dimensions](benchmarks/results/extensions.json)

$$
m_{\max}^{(5\to 6)}(k) =
\left\lfloor\frac{k(D_5(k)-D_3(k))-D_6(k)+D_2(k)}{2(k-1)}\right\rfloor .
$$

| `k` | Cubic `m_max` | `dim W_4` boundary / control | Quintic `m_max` | `dim W_6` boundary / control |
|---:|---:|---:|---:|---:|
| 3 | 1 | 3 / 6 | 2 | 5 / 10 |
| 4 | 5 | 11 / 19 | 11 | 32 / 36 |
| 5 | 10 | 21 / 30 | 32 | 79 / 85 |
| 6 | 17 | 35 / 42 | 73 | 167 / 174 |
| 7 | 27 | 55 / 63 | 145 | 318 / 322 |
| 8 | 40 | 81 / 90 | 264 | — |
| 9 | 56 | 113 / 117 | 446 | — |
| 10 | 77 | 155 / 175 | 715 | — |
| 11 | 101 | 203 / 220 | 1,097 | — |
| 12 | 130 | 261 / 285 | 1,625 | — |

## Memory accounting

A binary64 array with `r × c` entries occupies `8rc` bytes before solver workspace. The calculations use decimal MB, GB, and TB. The measured high-water marks use MiB (`2^20` bytes) as returned by `peak_rss_mb()`. [RSS conversion](src/oracle.py) · [Baseline ordering](src/baseline/ordering.py) · [Factorized ordering](src/optimized/ordering_opt.py)

| Geometry | Object or process | Dimensions or scope | Calculated array size | Measured peak |
|---|---|---|---:|---:|
| Normal 6L | All-pairs Stage 3 dense design, if materialized | 353,520 × 63,252 | 178.89 GB | Unmeasured |
| Normal 6L | Reduced Stage 3 streaming Gram | 2,880 × 2,880 | 66.36 MB | Unmeasured separately |
| Normal 6L | Stage 1 quartic system, dense SVD input only | 2,775 × 3,060 | 67.93 MB | SVD workspace unmeasured |
| Normal 6L | Stage 1 order-four extension design, before nuisance-column elimination | 5,220 × 2,880 | 120.27 MB | Least-squares workspace unmeasured |
| Normal 6L | Hypothetical dense polish Jacobian | 62,400 × 24,000 | 11.98 GB | Matrix-free polish workspace unmeasured |
| Contracting 80L | Hypothetical all-pairs Gram | 2,308,880 × 2,308,880 | 42.65 TB | Unmeasured |
| Contracting 80L | Hypothetical reduced `Hm` Gram | 115,200 × 115,200 | 106.17 GB | Unmeasured |
| Contracting 80L | One retained family of arrays in archived matrix-free Stage 3 | 1,624 pairs × 80 heads × 96 coordinates | 99,778,560 bytes (95.16 MiB) | Operator workspace unmeasured |
| Normal 6L | Lin-Opt `dd106` | Table 5 worker through extraction | — | 835.0 MiB |
| Normal 6L | R1SP `dd106` | Table 5 worker through evaluation | — | 316.4 MiB |
| Normal 6L | R1SP `pure_f64` | Table 5 worker through evaluation | — | 344.3 MiB |
| Contracting 80L | Archived R1SP `pure_f64` | extraction-process high-water mark, no polish | — | 2,229.6 MiB |

For the all-pairs design, each of `n` query pairs supplies up to `3d` scalar equations for `(H+m)(H+m−1)` unknowns. Underdetermination by counting requires `3dn < (H+m)(H+m−1)` under that sampling model. The current large-system Stage 3 uses matrix-free LSQR. Its 2 GiB cache decision and 256 MiB temporary-sizing target govern particular arrays. The benchmark records process RSS and leaves the operator's separate peak unmeasured. Part 1 reports the frozen extraction subprocess. Part 2 records both its extraction high-water mark and the worker high-water mark after evaluation. [Lin-Opt measurements](benchmarks/results/comparison.json) · [R1SP measurements](benchmarks/results/r1sp_comparison.json) · [Archive](benchmarks/results/r1sp_deep.json)
