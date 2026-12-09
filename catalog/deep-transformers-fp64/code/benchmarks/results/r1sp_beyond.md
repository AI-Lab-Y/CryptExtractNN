# Beyond-Lin Capabilities of R1SP (Strictly Normal Architectures, `n_test = 1,220`)

## 1. High-Dimensional Wide Normal Models (`d=32, 48, 64`, `d_ffn=1.5d`) & Native-C GeGLU in Pure `binary64`

| Case | Architecture | Activation | Mode | Topo | Time (s) | Queries | Pre `E_out` | Post `E_out` | Post `E_param` | RSS (MB) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `wide_2L_d32_f64` | `(2, 32, 4, 8, 48)` | silu | Mode 1 (1st-order) | EXACT | 135.87 | 206,686 | 5.06e-06 | **2.84e-08** | **2.56e-07** | 193.9 |
| `wide_4L_d32_f64` | `(4, 32, 4, 8, 48)` | silu | Mode 1 (1st-order) | EXACT | 201.43 | 325,316 | 2.12e-05 | **1.43e-07** | **6.63e-07** | 370.4 |
| `wide_2L_d48_f64` | `(2, 48, 4, 12, 72)` | silu | Mode 1 (1st-order) | EXACT | 180.75 | 232,737 | 6.90e-06 | **4.01e-08** | **7.13e-07** | 638.7 |
| `wide_2L_d64_f64` | `(2, 64, 4, 16, 96)` | silu | Mode 1 (1st-order) | EXACT | 232.85 | 334,268 | 9.67e-06 | **1.20e-07** | **1.84e-06** | 1495.9 |
| `geglu_2L_16_f64` | `(2, 16, 2, 8, 24)` | gelu | Mode 1 (1st-order) | EXACT | 6.30 | 52,571 | 8.49e-06 | **3.16e-08** | **2.22e-07** | 112.2 |
| `geglu_3L_12_f64` | `(3, 12, 2, 6, 18)` | gelu | Mode 2 (2nd+J1) | EXACT | 7.89 | 167,815 | 2.18e-05 | **2.42e-07** | **4.83e-06** | 91.1 |

## 2. Isolated Stage-1 FFN Noise & Real IEEE `float32` Ablation on `(2, 16, 2, 8, 24)` (Exact $M_{\mathrm{OV}}$ Supplied to Stage 1)

| Noise Regime | R1SP Mode 1 Queries | R1SP `sv_gap` | R1SP `max_d` | R1SP `max_g` | R1SP `med_g` | Lin-Opt (3rd-Order) `max_g` |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian 1e-9 | 61,548 | 867.3 | 1.20e-04 | **1.55e-04** | **3.49e-05** | 3.47e+06 |
| Gaussian 1e-8 | 46,161 | 87.9 | 4.84e-04 | **7.96e-04** | **1.49e-04** | 7.72e+05 |
| Gaussian 1e-7 | 46,161 | 27.3 | 1.85e-03 | **2.56e-03** | **4.45e-04** | 4.80e+05 |
| Gaussian 1e-6 | 46,161 | 5.4 | 1.51e-02 | **1.81e-02** | **4.69e-03** | 3.49e+05 |
| FP32-rounded f64 output | 46,161 | 2.3 | 2.66e-02 | **4.98e-02** | **8.70e-03** | 5.09e+07 |

## 3. Zero-Query Offline Residual-Inversion Layer Peeling Ablation (Known Outer Layer, `(3,12,2,6,18) -> (2,12,2,6,18)`)

| Peel Mode | Inversion Queries | Max Inversion Residual | Peeled 2L Queries | Pre-Pol 2L `E_out` | Full 3L Post-Pol `E_out` | Full 3L Post-Pol `E_param` |
|---|---:|---:|---:|---:|---:|---:|
| bottom | **0** | 8.37e-16 | 100,428 | 4.77e-07 | **7.42e-09** | **3.27e-07** |
| top | **0** | 7.46e-16 | 100,428 | 1.19e-05 | **4.69e-07** | **3.80e-06** |
