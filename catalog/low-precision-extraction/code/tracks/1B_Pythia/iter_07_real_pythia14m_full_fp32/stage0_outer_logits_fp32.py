"""Stage 0 (Module A): Black-Box Outer Interface Recovery (embed_out 50304x128 + Final LN)
& Memory-Safe Projected Tangential G0^perp / DG1^perp Oracle Wrapper.

Strictly zero ground-truth leakage, pure-NumPy IEEE-754 FP64 offline arithmetic (zero SciPy,
zero >64-bit libraries). All online calls pass exclusively through `RealPythia14MFP32Oracle`.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from target_real_pythia14m_fp32 import RealPythia14MFP32Oracle


def helmert_basis_fp64(d: int) -> np.ndarray:
    """Orthonormal Helmert basis U in R^{d x (d-1)} spanning 1_d^perp."""
    basis = np.zeros((d, d - 1), dtype=np.float64)
    for j in range(d - 1):
        k = j + 1
        scale = 1.0 / math.sqrt(k * (k + 1))
        basis[:k, j] = scale
        basis[k, j] = -k * scale
    return basis


def chebyshev_inv_nodes(eta_min: float, eta_max: float, q: int) -> np.ndarray:
    z_min, z_max = 1.0 / float(eta_max), 1.0 / float(eta_min)
    k = np.arange(q, dtype=np.float64)
    u = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * q))
    z = 0.5 * (z_min + z_max) + 0.5 * (z_max - z_min) * u
    return 1.0 / z


def extrapolator_weights(etas: np.ndarray, order: int = 0) -> np.ndarray:
    z = 1.0 / np.asarray(etas, dtype=np.float64)
    V = np.vander(z, N=len(z), increasing=True)
    rhs = np.zeros(len(z), dtype=np.float64)
    rhs[order] = 1.0
    return np.linalg.solve(V.T, rhs)


def _antipodal_orth_frames_pass(
    oracle: RealPythia14MFP32Oracle,
    basis: np.ndarray,
    *,
    tau: float,
    n_frames: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Stream antipodal orthogonal frames at non-saturating scale tau -> (A_hat, b_hat, queries)."""
    d, p = basis.shape
    V = oracle.config.vocab_size
    rng = np.random.default_rng(seed)

    G_zz = np.zeros((p, p), dtype=np.float64)
    Y_z = np.zeros((V, p), dtype=np.float64)
    b_acc = np.zeros(V, dtype=np.float64)
    n_pairs = 0

    for _ in range(n_frames):
        Q_fr, R_fr = np.linalg.qr(rng.standard_normal((p, p)))
        sgn = np.sign(np.diag(R_fr))
        sgn[sgn == 0.0] = 1.0
        Q_fr = Q_fr * sgn[None, :]
        Z_fr = math.sqrt(d) * Q_fr.T  # (p, p), rows have ||z|| = sqrt(d)

        X_pos = (tau * (Z_fr @ basis.T))[:, None, :].astype(np.float32)
        X_neg = (-tau * (Z_fr @ basis.T))[:, None, :].astype(np.float32)

        # P-29 exact quantized unit carrier direction actually fed to Final LN
        qp = X_pos[:, 0, :].astype(np.float64)
        qp -= qp.mean(axis=1, keepdims=True)
        zp = (qp / np.sqrt((qp * qp).mean(axis=1, keepdims=True))) @ basis

        step = 64
        for s in range(0, p, step):
            e = min(p, s + step)
            yp = oracle.forward_batch(X_pos[s:e])[:, 0, :].astype(np.float64)
            yn = oracle.forward_batch(X_neg[s:e])[:, 0, :].astype(np.float64)
            ydiff = 0.5 * (yp - yn)
            ysum = 0.5 * (yp + yn)
            z_blk = zp[s:e]
            G_zz += z_blk.T @ z_blk
            Y_z += ydiff.T @ z_blk
            b_acc += np.sum(ysum, axis=0)
            n_pairs += (e - s)

    A_hat = np.linalg.solve(G_zz, Y_z.T).T  # (V, p)
    b_hat = b_acc / float(n_pairs)          # (V,)
    return A_hat, b_hat, 2 * n_pairs


def recover_stage0_outer_from_logits(
    oracle: RealPythia14MFP32Oracle,
    basis: np.ndarray,
    *,
    n_frames: int = 4,
    tau_grid: Sequence[float] = (2.0**18, 2.0**20, 2.0**22, 2.0**24, 2.0**26),
    seed: int = 101,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Black-box self-calibrated Stage 0 recovery of canonical (A_out, b_eff) from 50,304-dim logits.

    Identifiable canonical objects:
      A_out = W_out @ diag(gamma_f) @ U  in R^{50304 x 127}  (equiv. W_tilde_out @ P)
      b_eff = W_out @ beta_f             in R^{50304}
    """
    t0 = time.perf_counter()
    d, p = basis.shape
    calls_before = oracle.calls
    rng_chk = np.random.default_rng(seed + 777)
    Zc = rng_chk.standard_normal((16, p))
    Zc *= math.sqrt(d) / np.linalg.norm(Zc, axis=1, keepdims=True)
    Z_full_c = Zc @ basis.T

    # Step 0a: Black-box tau selection via 1-frame self-consistency residual on 16 unseen directions
    sweep_log: Dict[str, float] = {}
    best_tau = float(tau_grid[-1])
    best_res = float("inf")
    for idx_t, tau in enumerate(tau_grid):
        A_tmp, b_tmp, _ = _antipodal_orth_frames_pass(
            oracle, basis, tau=float(tau), n_frames=1, seed=seed + 13 * idx_t
        )
        Xc = (float(tau) * Z_full_c)[:, None, :].astype(np.float32)
        Yc = oracle.forward_batch(Xc)[:, 0, :].astype(np.float64)
        qc = Xc[:, 0, :].astype(np.float64)
        qc -= qc.mean(axis=1, keepdims=True)
        zqc = (qc / np.sqrt((qc * qc).mean(axis=1, keepdims=True))) @ basis
        pred = zqc @ A_tmp.T + b_tmp[None, :]
        rel_res = float(np.linalg.norm(pred - Yc) / max(float(np.linalg.norm(Yc)), 1e-30))
        sweep_log[str(int(tau))] = rel_res
        if rel_res < best_res:
            best_res = rel_res
            best_tau = float(tau)
        del A_tmp, b_tmp

    # Step 0b: High-precision multi-frame antipodal orthogonal pass at black-box selected tau
    A_hat, b_hat, q_frames = _antipodal_orth_frames_pass(
        oracle, basis, tau=best_tau, n_frames=n_frames, seed=seed + 202
    )
    # Self-consistency residual of final 4-frame estimate
    Xc_f = (best_tau * Z_full_c)[:, None, :].astype(np.float32)
    Yc_f = oracle.forward_batch(Xc_f)[:, 0, :].astype(np.float64)
    qc_f = Xc_f[:, 0, :].astype(np.float64)
    qc_f -= qc_f.mean(axis=1, keepdims=True)
    zqc_f = (qc_f / np.sqrt((qc_f * qc_f).mean(axis=1, keepdims=True))) @ basis
    final_bb_res = float(
        np.linalg.norm((zqc_f @ A_hat.T + b_hat[None, :]) - Yc_f) / max(float(np.linalg.norm(Yc_f)), 1e-30)
    )

    _, R_A = np.linalg.qr(A_hat, mode="reduced")
    s_A = np.linalg.svd(R_A, compute_uv=False)
    meta = {
        "selected_tau": best_tau,
        "tau_sweep_bb_rel_res": sweep_log,
        "n_frames": n_frames,
        "final_frame_queries": q_frames,
        "total_stage0_calls": oracle.calls - calls_before,
        "final_bb_rel_res": final_bb_res,
        "A_hat_smax": float(s_A[0]),
        "A_hat_smin": float(s_A[-1]),
        "A_hat_cond": float(s_A[0] / max(s_A[-1], 1e-30)),
        "elapsed_sec": time.perf_counter() - t0,
    }
    return A_hat, b_hat, meta


class ProjectedLogitsOracle:
    """Black-box projected hidden-state wrapper over the full 50,304-dim FP32 Raw Logits oracle.

    Every online forward call faithfully computes and returns all 50,304 float32 logits;
    offline projection uses either full V=50,304 pseudoinverse or top-leverage V_sub=4,096 rows
    (selected strictly black-box from A_hat) for memory-safe, fast z_L recovery.
    """

    def __init__(
        self,
        oracle: RealPythia14MFP32Oracle,
        basis: np.ndarray,
        A_hat: np.ndarray,
        b_hat: np.ndarray,
        *,
        v_sub: int = 4096,
        calib_seed: int = 303,
    ) -> None:
        self.oracle = oracle
        self.config = oracle.config
        self.basis = np.asarray(basis, dtype=np.float64)
        self.d, self.p = self.basis.shape

        V = A_hat.shape[0]
        Q_A, R_A = np.linalg.qr(A_hat, mode="reduced")
        if v_sub <= 0 or v_sub >= V:
            self.idx_use = np.arange(V, dtype=np.int64)
            self.full_v = True
            self.P_T = np.ascontiguousarray(np.linalg.solve(R_A, Q_A.T).T)
            self.b_use = b_hat.copy()
            s_use = np.linalg.svd(R_A, compute_uv=False)
        else:
            lev = np.sum(Q_A * Q_A, axis=1)
            idx = np.argsort(-lev)[:v_sub]
            idx.sort()
            self.idx_use = idx
            self.full_v = False
            Qs, Rs = np.linalg.qr(A_hat[idx], mode="reduced")
            self.P_T = np.ascontiguousarray(np.linalg.solve(Rs, Qs.T).T)
            self.b_use = b_hat[idx].copy()
            s_use = np.linalg.svd(Rs, compute_uv=False)

        self.proj_cond = float(s_use[0] / max(s_use[-1], 1e-30))
        self.v_use = int(len(self.idx_use))

        # Black-box self-calibration of residual amplitude g0_rms_est (16 n=1 calls at eta=64)
        rng = np.random.default_rng(calib_seed)
        zc = rng.standard_normal((16, self.p))
        zc *= math.sqrt(self.d) / np.linalg.norm(zc, axis=1, keepdims=True)
        q64 = (64.0 * (zc @ self.basis.T))[:, None, :].astype(np.float32)
        zL = self.eval_zL_batch(q64)[:, 0, :]
        q64_f = q64[:, 0, :].astype(np.float64)
        qc = q64_f - q64_f.mean(axis=1, keepdims=True)
        sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
        zq = (qc / sig) @ self.basis
        g64 = sig * (zL - zq)
        self.g0_rms_est = float(np.sqrt(np.mean(g64 * g64)))

        # Self-calibrated DG1 blind3 window (for real g0_rms ~ 0.73 -> eta_min = 12, eta_max = 72)
        emin_dg1 = float(np.clip(round(16.0 * self.g0_rms_est / 4.0) * 4.0, 8.0, 96.0))
        self.etas_dg1 = chebyshev_inv_nodes(emin_dg1, 6.0 * emin_dg1, 3)

    def eval_zL_batch(
        self,
        inputs_bnd: np.ndarray,
        *,
        pos_slice: Sequence[int] = (),
        max_tokens_per_chunk: int = 320,
    ) -> np.ndarray:
        """Query full 50,304-dim online FP32 logits in chunks and project to z_L in R^p."""
        B, n, _ = inputs_bnd.shape
        n_out = len(pos_slice) if pos_slice else n
        out = np.empty((B, n_out, self.p), dtype=np.float64)
        step = max(1, max_tokens_per_chunk // n)
        for s in range(0, B, step):
            e = min(B, s + step)
            y32 = self.oracle.forward_batch(inputs_bnd[s:e])
            if pos_slice:
                y32 = y32[:, pos_slice, :]
            y_sel = y32 if self.full_v else y32[:, :, self.idx_use]
            out[s:e] = (y_sel.astype(np.float64) - self.b_use[None, None, :]) @ self.P_T
        return out

    def eval_G0_perp_n1(self, Z_p: np.ndarray, etas: np.ndarray, *, max_tokens_per_chunk: int = 384) -> np.ndarray:
        """Evaluate G0^perp(z) for n=1 inputs Z_p (N, p) with P-29 exact quantized carrier accounting."""
        w = extrapolator_weights(etas, order=0)
        full = Z_p @ self.basis.T
        acc = np.zeros((len(Z_p), self.p), dtype=np.float64)
        for wi, eta in zip(w, etas):
            q32 = (eta * full)[:, None, :].astype(np.float32)
            zL = self.eval_zL_batch(q32, max_tokens_per_chunk=max_tokens_per_chunk)[:, 0, :]
            q64 = q32[:, 0, :].astype(np.float64)
            qc = q64 - q64.mean(axis=1, keepdims=True)
            sig = np.sqrt((qc * qc).mean(axis=1, keepdims=True))
            zq = (qc / sig) @ self.basis
            g_eta = sig * (zL - zq)
            acc += wi * (g_eta - (np.sum(g_eta * zq, axis=1, keepdims=True) / float(self.d)) * zq)
        return acc

    def eval_G0_perp_seq_last(
        self, seq_p: np.ndarray, etas: np.ndarray, *, max_tokens_per_chunk: int = 320
    ) -> np.ndarray:
        """Evaluate G0^perp at last token of arbitrary (B, n, p) sequences."""
        B, n, _ = seq_p.shape
        w = extrapolator_weights(etas, order=0)
        seq_full = seq_p @ self.basis.T
        acc = np.zeros((B, self.p), dtype=np.float64)
        for wi, eta in zip(w, etas):
            q32 = (eta * seq_full).astype(np.float32)
            zL_last = self.eval_zL_batch(q32, pos_slice=(n - 1,), max_tokens_per_chunk=max_tokens_per_chunk)[:, 0, :]
            qy = q32[:, -1, :].astype(np.float64)
            qyc = qy - qy.mean(axis=1, keepdims=True)
            sig = np.sqrt((qyc * qyc).mean(axis=1, keepdims=True))
            zq = (qyc / sig) @ self.basis
            g_eta = sig * (zL_last - zq)
            acc += wi * (g_eta - (np.sum(g_eta * zq, axis=1, keepdims=True) / float(self.d)) * zq)
        return acc

    def eval_G0_perp_n2_pos1(
        self, X_p: np.ndarray, Y_p: np.ndarray, etas: np.ndarray, *, max_tokens_per_chunk: int = 320
    ) -> np.ndarray:
        return self.eval_G0_perp_seq_last(
            np.stack([X_p, Y_p], axis=1), etas, max_tokens_per_chunk=max_tokens_per_chunk
        )

    def eval_G0_perp_multilag_pos(
        self,
        X_p: np.ndarray,
        Y_p: np.ndarray,
        pos_list: Sequence[int],
        etas: np.ndarray,
        *,
        chunk_seqs: int = 2,
    ) -> np.ndarray:
        """Evaluate G0^perp([X, Y, Y, ..., Y]) simultaneously at all positions in `pos_list`."""
        B_n = len(Y_p)
        n_seq = max(pos_list) + 1
        w = extrapolator_weights(etas, order=0)
        Xf = X_p @ self.basis.T
        Yf = Y_p @ self.basis.T
        acc = np.zeros((B_n, len(pos_list), self.p), dtype=np.float64)
        for wi, eta in zip(w, etas):
            for s in range(0, B_n, chunk_seqs):
                e = min(B_n, s + chunk_seqs)
                bs = e - s
                q32 = np.empty((bs, n_seq, self.d), dtype=np.float32)
                q32[:, 0, :] = (eta * Xf[s:e]).astype(np.float32)
                q32[:, 1:, :] = (eta * Yf[s:e])[:, None, :].astype(np.float32)
                zL_sel = self.eval_zL_batch(q32, pos_slice=pos_list, max_tokens_per_chunk=bs * n_seq)
                qy = q32[:, 1, :].astype(np.float64)
                qyc = qy - qy.mean(axis=1, keepdims=True)
                sig = np.sqrt((qyc * qyc).mean(axis=1, keepdims=True))
                zq = (qyc / sig) @ self.basis
                g_eta = sig[:, None, :] * (zL_sel - zq[:, None, :])
                dots = np.sum(g_eta * zq[:, None, :], axis=2, keepdims=True) / float(self.d)
                acc[s:e] += wi * (g_eta - dots * zq[:, None, :])
        return acc

    def eval_DG1_perp_n2(
        self, X_p: np.ndarray, Y_p: np.ndarray, etas: np.ndarray | None = None
    ) -> np.ndarray:
        """Evaluate causal DG1^perp([X, Y]) = G1^perp([X, Y]) - G1^perp([Y]) via blind3."""
        et = self.etas_dg1 if etas is None else np.asarray(etas, dtype=np.float64)
        w1 = extrapolator_weights(et, order=1)
        Xf = X_p @ self.basis.T
        Yf = Y_p @ self.basis.T
        acc = np.zeros((len(Y_p), self.p), dtype=np.float64)
        for wi, eta in zip(w1, et):
            q2 = np.stack([(eta * Xf), (eta * Yf)], axis=1).astype(np.float32)
            q1 = (eta * Yf)[:, None, :].astype(np.float32)
            zL2 = self.eval_zL_batch(q2, pos_slice=(1,), max_tokens_per_chunk=320)[:, 0, :]
            zL1 = self.eval_zL_batch(q1, max_tokens_per_chunk=320)[:, 0, :]
            qy = q1[:, 0, :].astype(np.float64)
            qyc = qy - qy.mean(axis=1, keepdims=True)
            sig = np.sqrt((qyc * qyc).mean(axis=1, keepdims=True))
            zqy = (qyc / sig) @ self.basis
            diff = sig * (zL2 - zL1)
            acc += wi * (diff - (np.sum(diff * zqy, axis=1, keepdims=True) / float(self.d)) * zqy)
        return acc
