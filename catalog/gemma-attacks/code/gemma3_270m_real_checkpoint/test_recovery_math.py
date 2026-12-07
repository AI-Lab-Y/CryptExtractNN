"""小规模独立代数测试：验证三种观测、双重居中、Gram 与右基恢复。

这不是 Gemma 实验结果，只验证实现中的线性代数。运行：
    python test_recovery_math.py
"""
from __future__ import annotations

import gc
import json
import tempfile
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

import run_gemma3_full_output_recovery as R

HERE = Path(__file__).resolve().parent


def main() -> None:
    rng = np.random.default_rng(9917)
    n_train, n_test, vocab, rank = 12, 5, 80, 5
    true_head = rng.normal(size=(vocab, rank))
    train_raw = rng.normal(size=(n_train, rank)) @ true_head.T
    test_raw = rng.normal(size=(n_test, rank)) @ true_head.T
    results = {"scope": "small_synthetic_algebra_test_only", "modes": {}}
    with tempfile.TemporaryDirectory(dir=HERE, prefix="math_test_") as temporary:
        root = Path(temporary)
        for mode in R.MODES:
            train, _ = R.transform_raw(train_raw, mode)
            test, _ = R.transform_raw(test_raw, mode)
            train_path = root / f"{mode}_train.f64"
            test_path = root / f"{mode}_test.f64"
            train_mm = np.memmap(train_path, mode="w+", dtype=np.float64, shape=train.shape)
            test_mm = np.memmap(test_path, mode="w+", dtype=np.float64, shape=test.shape)
            train_mm[:] = train
            test_mm[:] = test
            train_mm.flush()
            test_mm.flush()
            mean = R.compute_training_mean(train_mm)
            gram = R.centered_query_gram(train_mm, mean, block=4)
            values, vectors = eigh(gram, check_finite=False)
            values = values[::-1]
            vectors = vectors[:, ::-1]
            singular = np.sqrt(np.maximum(values[:rank], 0.0))
            q, basis_gram = R.recover_right_subspace(
                train_mm, mean, np.ascontiguousarray(vectors[:, :rank]), singular,
                vocab_block=16, path=root / f"{mode}_basis.f64",
            )
            heldout = R.heldout_projection(test_mm, mean, q, basis_gram, vocab_block=16)
            centered_true = true_head - true_head.mean(axis=0, keepdims=True)
            projection = q @ (q.T @ centered_true)
            truth_projection_relative = float(
                np.linalg.norm(centered_true - projection) / np.linalg.norm(centered_true)
            )
            results["modes"][mode] = {
                "heldout_relative_residual": heldout["heldout_relative_residual"],
                "truth_projection_relative_error": truth_projection_relative,
            }
            if heldout["heldout_relative_residual"] > 1e-10:
                raise AssertionError((mode, heldout))
            if truth_projection_relative > 1e-10:
                raise AssertionError((mode, truth_projection_relative))
            # Windows 下必须先释放 memmap，再清理临时目录。
            del q, train_mm, test_mm, projection
            gc.collect()
    path = HERE / "math_test_results.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
