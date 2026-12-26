import numpy as np
import pytest

from src.envelope import extremum, witness


@pytest.mark.parametrize("m", [0.0, 0.01, 0.2, 0.6, 1.0])
@pytest.mark.parametrize("u", [0.0, 0.02, 0.2, 1.0, 3.0])
@pytest.mark.parametrize("v,d", [(0.0, 1.0), (1.0, 0.0), (0.02, 3.0), (4.0, 0.1)])
def test_tightness(m, u, v, d):
    bound, p, q, base, shift = witness(m, u, v, d)
    np.testing.assert_allclose(q @ (base + shift) - p @ base, bound, atol=1.0e-12)
    assert min(p) >= 0 and min(q) >= 0
    if m == 1:
        np.testing.assert_allclose(bound, v + d * np.tanh(u / 2), atol=1.0e-12)


def test_nonextremal_trials():
    r = np.random.default_rng(7730)
    for _ in range(256):
        n = 14
        mask = r.random(n) < r.random()
        p = r.dirichlet(np.ones(n))
        m = np.clip(p[mask].sum(), 0, 1)
        u = r.random() * 2
        q = p * np.exp(r.uniform(-u, u, n) * mask)
        q /= q.sum()
        v = r.standard_normal((n, 4))
        diameter = np.linalg.norm(v[None] - v[:, None], axis=2).max()
        dv = r.standard_normal(v.shape) * mask[:, None]
        value = np.linalg.norm(dv, axis=1).max()
        bound, _ = extremum(m, u, value, diameter)
        assert np.linalg.norm(q @ (v + dv) - p @ v) <= bound + 1e-11
        assert bound <= value + diameter * np.tanh(u / 2) + 1e-11
