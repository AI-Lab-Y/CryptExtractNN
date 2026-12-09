# Part 1: Literal Unmodified Pre-Overhaul Method Depth Frontier (`64-bit` vs `128-bit`)

- **Untouched Pre-Overhaul Snapshot**: `/Users/jiamingliu/Desktop/tmp/transformer-extraction/benchmarks/legacy_snapshot_nov30` (`legacy_src=0615635a1328b28a`, `legacy_dylib=02ef5cf95d830b92`)
- **Current Audited Evaluator**: `eval_sha=a960d83980e8c98e` (`n_test = 1,220`, strict `H1*dh == d` & `d_ffn > d`)
- **Manifest Status (`prov=ea785b9ee2a72eb7`)**: `66/66` completed (`10` PASS, `35` FAIL/INFEASIBLE/ERR, `21` TIMEOUT/UNMEASURED, `0` INTERRUPTED, `0` PENDING)

| Case | Method | Arch `(L,d,H1,dh,df)` | Prec | Seed | Status | Time(s) | Topo | `bin_dev` | Pre `E_out` | Post `E_out` | Post `E_attn` | Post `E_ffn` | Notes |
|---|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---|
| `S1_linbase_2L_f64` | `lin_baseline` | `(2, 20, 2, 10, 40)` | `pure_f64` | 42 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: 0/src/baseline/attention.py", line 245, in recover_attention_ba |
| `S1_linbase_2L_f64` | `lin_baseline` | `(2, 20, 2, 10, 40)` | `pure_f64` | 1000 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: _legacy_extract_main attn = recover_attention_baseline(orc, |
| `S1_linbase_4L_f64` | `lin_baseline` | `(4, 20, 2, 10, 40)` | `pure_f64` | 42 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: _legacy_extract_main attn = recover_attention_baseline(orc, |
| `S1_linbase_4L_f64` | `lin_baseline` | `(4, 20, 2, 10, 40)` | `pure_f64` | 1000 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: _legacy_extract_main attn = recover_attention_baseline(orc, |
| `S1_linbase_6L_f64` | `lin_baseline` | `(6, 20, 2, 10, 40)` | `pure_f64` | 42 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: _legacy_extract_main attn = recover_attention_baseline(orc, |
| `S1_linbase_6L_f64` | `lin_baseline` | `(6, 20, 2, 10, 40)` | `pure_f64` | 1000 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: _legacy_extract_main attn = recover_attention_baseline(orc, |
| `S1_linbase_4L_dd106` | `lin_baseline` | `(4, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 900s (accuracy UNMEASURED) |
| `S1_linbase_4L_dd106` | `lin_baseline` | `(4, 20, 2, 10, 40)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 900s (accuracy UNMEASURED) |
| `S1_linbase_6L_dd106` | `lin_baseline` | `(6, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S1_linbase_6L_dd106` | `lin_baseline` | `(6, 20, 2, 10, 40)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S1_linbase_6L_mpfr113` | `lin_baseline` | `(6, 20, 2, 10, 40)` | `mpfr113` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S1_linbase_8L_dd106` | `lin_baseline` | `(8, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S1_linbase_10L_dd106` | `lin_baseline` | `(10, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S1_linbase_12L_dd106` | `lin_baseline` | `(12, 20, 2, 10, 40)` | `dd106` | 42 | **INFEASIBLE** | - | - | - | - | - | - | - | Cubic D3->D4 capacity exceeded: m=480 > max_m_cubic(d-2)=418 |
| `S1_linopt_2L_f64` | `lin_opt` | `(2, 20, 2, 10, 40)` | `pure_f64` | 42 | **PASS** | 24.1 | EXACT | `7.09e-03` | `8.28e-03` | `8.29e-07` | `3.38e-06` | `9.62e-08` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_2L_f64` | `lin_opt` | `(2, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 22.3 | ERR(h=0,f=0,b=1) | `6.13e-01` | `1.09e+00` | `3.44e-05` | `1.16e-04` | `2.14e-06` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_4L_f64` | `lin_opt` | `(4, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 80.6 | ERR(h=0,f=93,b=392) | `3.41e+00` | `8.52e+00` | `4.34e+00` | `1.00e+00` | `2.11e+02` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_4L_f64` | `lin_opt` | `(4, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 78.8 | ERR(h=0,f=35,b=100) | `1.75e+00` | `3.92e+00` | `1.43e+00` | `2.08e-01` | `8.09e+00` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_6L_f64` | `lin_opt` | `(6, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 222.8 | ERR(h=2,f=179,b=1005) | `4.57e+00` | `1.28e+01` | `9.50e+00` | `2.22e+01` | `2.18e+03` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_6L_f64` | `lin_opt` | `(6, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 200.1 | ERR(h=0,f=152,b=690) | `3.39e+00` | `9.68e+00` | `7.48e+00` | `1.21e+00` | `1.12e+03` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_4L_dd106` | `lin_opt` | `(4, 20, 2, 10, 40)` | `dd106` | 42 | **PASS** | 58.4 | EXACT | `1.13e-05` | `4.44e-05` | `2.34e-07` | `4.41e-08` | `8.98e-07` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_4L_dd106` | `lin_opt` | `(4, 20, 2, 10, 40)` | `dd106` | 1000 | **PASS** | 57.8 | EXACT | `1.97e-06` | `5.22e-06` | `2.00e-08` | `7.26e-09` | `2.30e-08` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_6L_dd106` | `lin_opt` | `(6, 20, 2, 10, 40)` | `dd106` | 42 | **PASS** | 211.5 | EXACT | `2.95e-06` | `8.91e-06` | `1.99e-07` | `1.58e-08` | `2.09e-07` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_6L_dd106` | `lin_opt` | `(6, 20, 2, 10, 40)` | `dd106` | 1000 | **PASS** | 148.3 | EXACT | `1.76e-05` | `5.29e-05` | `9.53e-07` | `7.13e-08` | `2.03e-06` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_6L_mpfr113` | `lin_opt` | `(6, 20, 2, 10, 40)` | `mpfr113` | 42 | **PASS** | 392.3 | EXACT | `2.96e-06` | `1.02e-05` | `2.38e-07` | `1.74e-08` | `2.71e-07` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_8L_dd106` | `lin_opt` | `(8, 20, 2, 10, 40)` | `dd106` | 42 | **FAIL** | 330.7 | EXACT | `8.84e-04` | `6.50e-03` | `3.34e-04` | `1.06e-05` | `1.40e-04` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_10L_dd106` | `lin_opt` | `(10, 20, 2, 10, 40)` | `dd106` | 42 | **FAIL** | 535.4 | ERR(h=19,f=360,b=4400) | `1.61e-01` | `1.28e+03` | `7.87e+02` | `1.05e+02` | `2.51e+07` | `lin_opt_cubic_3to4` / `opt_qk` |
| `S1_linopt_12L_dd106` | `lin_opt` | `(12, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S1_v1_4L_f64` | `r1sp_v1` | `(4, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 83.4 | EXACT | `3.23e-02` | `5.52e-02` | `3.20e-05` | `2.01e-04` | `1.35e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_4L_f64` | `r1sp_v1` | `(4, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 85.7 | EXACT | `1.59e-02` | `6.43e-02` | `1.48e-05` | `2.47e-04` | `8.48e-07` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_6L_f64` | `r1sp_v1` | `(6, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 182.5 | EXACT | `2.61e-02` | `8.30e-02` | `1.14e-03` | `2.01e-02` | `3.65e-05` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_6L_f64` | `r1sp_v1` | `(6, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 186.7 | EXACT | `2.46e-02` | `8.31e-02` | `6.62e-04` | `1.01e-02` | `2.34e-05` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_8L_f64` | `r1sp_v1` | `(8, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 271.2 | EXACT | `4.00e-02` | `1.81e-01` | `3.52e-03` | `1.50e-02` | `3.46e-04` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_8L_f64` | `r1sp_v1` | `(8, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 272.1 | EXACT | `4.15e-02` | `1.31e-01` | `1.09e-03` | `4.93e-03` | `1.99e-03` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_10L_f64` | `r1sp_v1` | `(10, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 325.1 | EXACT | `1.27e-01` | `7.92e-01` | `2.65e-01` | `7.86e-01` | `5.35e-03` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_10L_f64` | `r1sp_v1` | `(10, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 328.3 | EXACT | `1.49e-01` | `9.55e-01` | `9.00e-02` | `6.47e-01` | `9.24e-03` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_12L_f64` | `r1sp_v1` | `(12, 20, 2, 10, 40)` | `pure_f64` | 42 | **FAIL** | 561.8 | ERR(h=24,f=441,b=6226) | `5.93e-01` | `7.15e+02` | `4.58e+01` | `4.80e+11` | `7.30e+02` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_12L_f64` | `r1sp_v1` | `(12, 20, 2, 10, 40)` | `pure_f64` | 1000 | **FAIL** | 468.3 | ERR(h=19,f=438,b=5237) | `1.34e+01` | `1.92e+01` | `1.52e+01` | `1.94e+08` | `4.96e+02` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_6L_dd106` | `r1sp_v1` | `(6, 20, 2, 10, 40)` | `dd106` | 42 | **PASS** | 109.5 | EXACT | `1.64e-05` | `4.90e-05` | `4.37e-07` | `4.74e-08` | `3.60e-07` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_6L_dd106` | `r1sp_v1` | `(6, 20, 2, 10, 40)` | `dd106` | 1000 | **PASS** | 105.5 | EXACT | `1.21e-05` | `4.65e-05` | `5.53e-07` | `4.12e-08` | `8.54e-07` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_8L_dd106` | `r1sp_v1` | `(8, 20, 2, 10, 40)` | `dd106` | 42 | **PASS** | 173.2 | EXACT | `2.77e-05` | `1.74e-04` | `4.59e-06` | `1.54e-07` | `2.67e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_8L_dd106` | `r1sp_v1` | `(8, 20, 2, 10, 40)` | `dd106` | 1000 | **PASS** | 174.8 | EXACT | `2.75e-05` | `8.75e-05` | `8.82e-06` | `1.24e-07` | `4.12e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_10L_dd106` | `r1sp_v1` | `(10, 20, 2, 10, 40)` | `dd106` | 42 | **FAIL** | 253.5 | EXACT | `4.30e-02` | `1.89e-04` | `2.05e-05` | `3.52e-06` | `5.54e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_10L_dd106` | `r1sp_v1` | `(10, 20, 2, 10, 40)` | `dd106` | 1000 | **FAIL** | 258.6 | EXACT | `1.20e-01` | `1.87e-04` | `1.26e-05` | `3.27e-07` | `5.54e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_12L_dd106` | `r1sp_v1` | `(12, 20, 2, 10, 40)` | `dd106` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S1_v1_12L_dd106` | `r1sp_v1` | `(12, 20, 2, 10, 40)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S1_v1_14L_dd106` | `r1sp_v1` | `(14, 20, 2, 10, 40)` | `dd106` | 42 | **FAIL** | 1301.7 | ERR(h=19,f=498,b=6398) | `8.91e+00` | `2.05e+01` | `1.85e+01` | `6.14e+02` | `9.30e+03` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_10L_mpfr113` | `r1sp_v1` | `(10, 20, 2, 10, 40)` | `mpfr113` | 42 | **FAIL** | 688.0 | EXACT | `4.41e-02` | `1.84e-04` | `8.87e-06` | `4.54e-06` | `3.46e-06` | `r1sp_mode2_hessian_free_j1` / `opt_qk` |
| `S1_v1_12L_mpfr113` | `r1sp_v1` | `(12, 20, 2, 10, 40)` | `mpfr113` | 42 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S2_v1_4L_d64_f64` | `r1sp_v1` | `(4, 64, 4, 16, 96)` | `pure_f64` | 1000 | **FAIL** | 517.4 | EXACT | `9.30e-06` | `5.37e-05` | `3.81e-06` | `2.13e-05` | `8.05e-08` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_4L_d64_f64` | `r1sp_v1` | `(4, 64, 4, 16, 96)` | `pure_f64` | 1001 | **FAIL** | 504.9 | EXACT | `1.11e-05` | `7.89e-05` | `6.30e-06` | `2.27e-05` | `1.20e-07` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_8L_d64_f64` | `r1sp_v1` | `(8, 64, 4, 16, 96)` | `pure_f64` | 1000 | **FAIL** | 1007.5 | EXACT | `3.11e-02` | `9.10e-05` | `8.28e-05` | `5.95e-05` | `8.17e-07` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_8L_d64_f64` | `r1sp_v1` | `(8, 64, 4, 16, 96)` | `pure_f64` | 1001 | **FAIL** | 965.7 | EXACT | `5.28e-02` | `1.42e-04` | `1.08e-04` | `2.70e-05` | `9.16e-07` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_10L_d64_f64` | `r1sp_v1` | `(10, 64, 4, 16, 96)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S2_v1_12L_d64_f64` | `r1sp_v1` | `(12, 64, 4, 16, 96)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1500s (accuracy UNMEASURED) |
| `S2_v1_4L_d64_dd106` | `r1sp_v1` | `(4, 64, 4, 16, 96)` | `dd106` | 1000 | **FAIL** | 332.5 | EXACT | `8.22e-06` | `4.63e-05` | `2.00e-05` | `1.71e-05` | `3.43e-07` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_8L_d64_dd106` | `r1sp_v1` | `(8, 64, 4, 16, 96)` | `dd106` | 1000 | **FAIL** | 887.1 | EXACT | `3.11e-02` | `8.50e-05` | `7.96e-05` | `4.82e-05` | `6.13e-07` | `r1sp_mode1_1st_order_jacobian` / `antipodal_rank_dh_als_projected_T` |
| `S2_v1_12L_d64_dd106` | `r1sp_v1` | `(12, 64, 4, 16, 96)` | `dd106` | 1000 | **ERROR** | - | - | - | - | - | - | - | Legacy extractor exited 1: ov30/src/r1sp/ffn_r1sp.py", line 162, in _recover_ffn_r1sp_mode |
| `S3_v1_4L_dh32_f64` | `r1sp_v1` | `(4, 128, 4, 32, 256)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1200s (accuracy UNMEASURED) |
| `S3_v1_8L_dh32_f64` | `r1sp_v1` | `(8, 128, 4, 32, 256)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1500s (accuracy UNMEASURED) |
| `S3_v1_4L_dh32_dd106` | `r1sp_v1` | `(4, 128, 4, 32, 256)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S3_v1_8L_dh32_dd106` | `r1sp_v1` | `(8, 128, 4, 32, 256)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 2400s (accuracy UNMEASURED) |
| `S4_v1_8L_d128_f64` | `r1sp_v1` | `(8, 128, 8, 16, 256)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1500s (accuracy UNMEASURED) |
| `S4_v1_12L_d128_f64` | `r1sp_v1` | `(12, 128, 8, 16, 256)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 1800s (accuracy UNMEASURED) |
| `S4_v1_16L_d128_f64` | `r1sp_v1` | `(16, 128, 8, 16, 256)` | `pure_f64` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 2400s (accuracy UNMEASURED) |
| `S4_v1_8L_d128_dd106` | `r1sp_v1` | `(8, 128, 8, 16, 256)` | `dd106` | 1000 | **UNMEASURED (TIMEOUT)** | - | - | - | - | - | - | - | Extraction exceeded timeout of 2400s (accuracy UNMEASURED) |
