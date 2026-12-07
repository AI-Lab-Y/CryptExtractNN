"""Fast portability checks; this does not replace a full extraction run."""
import tempfile
from pathlib import Path

import numpy as np

from bert_core import PreLNBert, G0_analytic, gelu
from e2e import Oracle, effective_truth, EquivModel
from run_generic import main


def main_test():
    model = PreLNBert(d=8, L=1, Hl=2, dff=2, seed=123)
    oracle = Oracle(model)
    assert oracle.B.shape == (8, 7)
    assert np.allclose(oracle.B.T @ oracle.B, np.eye(7), atol=1e-12)
    assert np.abs(oracle.B.T @ np.ones(8)).max() < 1e-12

    rng = np.random.default_rng(9)
    X = rng.standard_normal((8, 3))
    Y1 = model(X)
    Y2 = model(X)
    assert Y1.shape == X.shape and np.array_equal(Y1, Y2)
    assert np.isfinite(Y1).all()
    assert abs(gelu(0.0)) < 1e-15

    x = rng.standard_normal((7, 2))
    x *= oracle.R / np.linalg.norm(x, axis=0, keepdims=True)
    # G0_analytic has no segment mask, so compare one isolated token at a time.
    err = max(np.abs(G0_analytic(model, oracle.B @ x[:, j:j+1])
                     - oracle.G01(x[:, j:j+1])).max() for j in range(x.shape[1]))
    assert err < 1e-7, err

    truth = effective_truth(model, oracle.B)
    assert len(truth) == 1 and len(truth[0]['Mh']) == 2
    assert truth[0]['G'].shape == (2, 7)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / 'nested' / 'smoke'
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez(prefix.with_name(prefix.name + '_test.npz'), x=x)
        assert prefix.with_name(prefix.name + '_test.npz').exists()
    print(f'PASS: forward, centered basis, G0 oracle (max error {err:.3e}), shapes and I/O')


if __name__ == '__main__':
    main_test()
