"""R1SP: Rank-1 Differential Subspace Pursuit — A New Low-Order Cryptanalytic Extraction Framework.

Completely replaces Lin et al.'s (2026) 3rd-order spherical cubic + degree 3->4 polynomial
prolongation + overlapping coordinate-subset stitching with:
  1. Mode 1 (Pure 1st-Order Jacobian R1SP): ZERO 2nd or 3rd derivatives, ZERO D_4(k) prolongation,
     ZERO subset stitching; O(m*d*k) RAM; covers ALL realistic wide LLM aspect ratios (2m <= 0.72 d k).
  2. Mode 2 (2nd-Order Hessian + Free 1st-Order Linear Solve R1SP): ZERO 3rd derivatives, ZERO D_4(k);
     O(m*d*K_2) RAM (~150 MB on 6-layer vs 835 MB Opt1B / 179 GB naive); pushes pure binary64 to 5-6 layers!
  3. Supports BOTH SwiGLU (SiLU) and GeGLU (GELU) via exact even/odd parity decomposition.
  4. Includes Offline Residual-Inversion Layer-by-Layer Peeling (zero-query Newton layer inversion).
"""

from .subspace_pursuit import refine_plane_schur_gn, solve_r1sp_subspace
from .deep_attention import recover_attention_deep, recover_ov_lowrank, recover_qk_deep, solve_lowrank_subspace
from .ffn_r1sp import recover_ffn_r1sp
from .pipeline import R1SPExtractionResult, run_r1sp_extraction
from .residual_peeling import (
    GeGLUOracle,
    NoisyOracle,
    PythonOracleAdapter,
    ResidualInvertedOracle,
    invert_layer_offline,
)

__all__ = [
    "refine_plane_schur_gn",
    "solve_r1sp_subspace",
    "solve_lowrank_subspace",
    "recover_ov_lowrank",
    "recover_qk_deep",
    "recover_attention_deep",
    "recover_ffn_r1sp",
    "R1SPExtractionResult",
    "run_r1sp_extraction",
    "PythonOracleAdapter",
    "GeGLUOracle",
    "NoisyOracle",
    "ResidualInvertedOracle",
    "invert_layer_offline",
]
