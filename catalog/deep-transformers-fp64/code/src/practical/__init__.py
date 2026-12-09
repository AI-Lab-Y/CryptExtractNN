"""Practical Real-World Cryptanalytic Extraction Suite.

Extends R1SP to:
  1. Hardware-accelerated Apple Accelerate AMX BLAS multi-precision oracle:
       - binary64 (PREC_F64 = 0, 100x faster on wide d=256..768 models)
       - real IEEE float32 (PREC_F32 = 3)
       - real Mixed-Precision AMP FP16 / BF16 (PREC_AMP_FP16 = 4, PREC_AMP_BF16 = 5)
       - real Pure FP16 / BF16 everywhere (PREC_PURE_FP16 = 6, PREC_PURE_BF16 = 7)
  2. Real pretrained HuggingFace Llama/SmolLM checkpoint loader (zero PyTorch dependency!)
  3. Sub-Probe R1SP (k_probe << d) & Sub-Probe LR-OV (k_ov << d) for 6M-100M+ parameter models
  4. Practical low-precision extraction algorithms:
       - End-to-end real IEEE float32 (moderate scales + multi-lag anti-aligned RoPE + eta=1 polish)
       - End-to-end real AMP-FP16 & AMP-BF16 (Cross-Coordinate Zero-Masked QBC Super-Resolution + Stein + polish)
       - Practical Pure FP16 & Pure BF16 extraction (low-scale Stein/macroscopic R1SP + overdetermined eta=1 polish)
"""
