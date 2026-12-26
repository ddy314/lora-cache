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


def test_both_branches_against_search():
    rng = np.random.default_rng(9448)
    for _ in range(100):
        m, u, v, d = rng.uniform(0, 1, 4)
        a, b = np.exp(-u), np.exp(u)
        # Vary the distribution of the foreign mass over the two endpoints.
        hi = np.linspace(0, m, 10001)
        z = 1 - m + a * (m - hi) + b * hi
        tv = np.maximum(hi * (b / z - 1), (m - hi) * (1 - a / z))
        scores = d * tv + v * (1 - (1 - m) / z)
        bound, z_star = extremum(m, u, v, d)
        assert z_star >= 1
        assert -1e-13 <= bound - max(scores) < 5e-8


@pytest.mark.parametrize("u", [1.0e-20, 1.0e-10, 0.01, 0.7, 7.0])
def test_small_mass_slope(u):
    m = 1e-13
    bound, _ = extremum(m, u, 0.0, 8.0)
    assert bound / m == pytest.approx(8 * np.expm1(u), rel=2e-9, abs=0.0)


@pytest.mark.parametrize("omega", [0.0, 1e-20, 1e-5, 0.01, 0.3, 2, 17, 100, 1e4])
def test_specht(omega):
    from src.envelope import softmax_kl

    bound = softmax_kl(omega)
    assert 0 <= bound <= omega
    if omega < 1e-4:
        assert bound == pytest.approx(omega**2 / 8, abs=0, rel=1e-10)
    elif omega > 1000:
        assert bound == pytest.approx(omega - np.log(omega) - 1)
    else:
        upper = (1.0 - omega / np.expm1(omega)) / omega
        kl = np.log1p(upper * np.expm1(omega)) - upper * omega
        assert bound == pytest.approx(kl, abs=1e-14)
