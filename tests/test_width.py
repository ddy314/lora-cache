import numpy as np

from scripts.width import empirical_width
from src.spectral import banks


def test_measured_tail_and_coefficient_oracle():
    w, a, b = banks(m=4, d=8, scale=0.3)
    n, m = w.shape[0], 4
    # Opposite pairs give identity second moment after summing with weight one.
    x = np.vstack([np.eye(n), -np.eye(n)]) / np.sqrt(2)
    for val, ratio in [(a, 0.0), (b, 1.0)]:
        blocks = [x @ w, *[x @ (w + delta) for delta in val]]
        curve = empirical_width(blocks, [0, 1, 2, 4, 8, 16, 32])
        for k, v in curve["anchored"].items():
            expected = ratio * (m * 8 - int(k)) * 0.3**2
            np.testing.assert_allclose(v, expected, atol=1e-12)
            assert curve["free"][k] <= v + 1e-12


def test_affine_oracle_independent_svd():
    rng = np.random.default_rng(328)
    t = [rng.normal(size=(75, 8)) + i for i in range(4)]
    curve = empirical_width(t, [0, 1, 7, 24])
    f = np.column_stack(t)
    f -= f.mean(axis=0)
    x, y = f[:, :8], f[:, 8:]
    rem = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    for k in curve["anchored"]:
        a = int(k)
        for mode, z, w in [("free", f, 8 + a), ("anchored", rem, a)]:
            expected = (np.linalg.svd(z, compute_uv=False)[w:] ** 2).sum()
            np.testing.assert_allclose(curve[mode][k], expected, rtol=1.0e-12, atol=1.0e-12)
