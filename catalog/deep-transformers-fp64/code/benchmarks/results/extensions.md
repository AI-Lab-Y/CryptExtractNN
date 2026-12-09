# Beyond-Barrier Optimizations & Extensions Benchmark

| Setting | Time (s) | Queries | E_out | E_param | Extra Metric | Isolated Peak RSS (MB) |
|---|---:|---:|---:|---:|---|---:|
| 1. Full d_head=d + Unknown RoPE + Gains | 9.00 | 230,346 | 1.15e-11 | 2.86e-11 | E_rope=1.86e-13 | 96.5 |
| 2. Beyond H<=d & 2*dh<=d+1 (L=2,d=8,H=10,dh=6) | 42.49 | 241,506 | 3.95e-08 | 1.36e-06 | — | 99.8 |
| 3. Triple-Barrier Breaker (d=7,H=10>7,2dh=12>8,m=24>10) | 38.67 | 284,778 | 4.36e-07 | 7.70e-06 | — | 103.0 |
| 4. Final RMSNorm + Gain + Logits (V=24) | 5.98 | 182,400 | 1.52e-09 | 5.52e-09 | E_unemb=7.50e-12 | 85.7 |
| 5. GQA (H=4, H_kv=2) Auto-Discovery + Gains | 9.32 | 43,867 | 2.81e-11 | 1.15e-10 | H_kv=[2,2] auto-grouped | 90.2 |
| 6. Full Additive Biases (all 7 proj biases) | 7.26 | 84,792 | 9.10e-06 | 1.47e-05 | — | 86.6 |
| 7. Exact MPFR binary128 Verification (2,12,3,4,16) | 6.50 | 63,327 | 1.06e-10 | 2.88e-10 | exact MPFR 113-bit | 93.7 |
