import numpy as np

from src.spectral import audit, banks, design, joint, nominal_width, skew_design, witness


def test_real_design():
    for m in range(1, 7):
        q = design(m)
        for i, x in enumerate(q):
            for j, y in enumerate(q):
                np.testing.assert_array_equal(x.T @ y + y.T @ x, 2 * (i == j) * q[0])


def test_all_matched_but_width():
    result = audit(transverse=True)
    assert result["no_anchor"] == [72, 88]
    assert result["timeline"][-1]["disjoint"] == 96
    assert result["timeline"][-1]["aligned"] == 72
    for m in (2, 3, 4, 5):
        w, a, b = banks(m, 32, transverse=True)
        z = np.linspace(-0.75, 1.25, m + 1)
        k = np.vstack([c * np.eye(32) for c in z])
        x, y = [joint(w, h) @ k for h in (a, b)]
        np.testing.assert_allclose(x.T @ x, y.T @ y, atol=1e-12)
        assert nominal_width(joint(w, b)) - 32 == m * (nominal_width(joint(w, a)) - 32)


def test_witness():
    rng = np.random.default_rng(437)
    for n, d, k in [(17, 3, 9), (60, 12, 25), (21, 4, 9)]:
        x = rng.normal(size=(n, k))
        e = rng.normal(size=(n, d))
        p, q = witness(x, e)
        np.testing.assert_allclose(p @ e, q @ e, atol=1e-12)
        assert (p >= 0).all() and (q >= 0).all() and np.isclose(p.sum(), 1) and np.isclose(q.sum(), 1)
        assert np.linalg.norm((p - q) @ x) >= 2 * np.linalg.svd(x - x.mean(0), compute_uv=False)[
            d
        ] / np.sqrt(n)


def test_maximal_separation():
    checked = audit()
    assert checked["no_anchor"] == [64, 88]
    assert checked["timeline"][-1]["aligned"] == 64
    assert checked["timeline"][-1]["disjoint"] == 96
    for m in range(1, 7):
        q = skew_design(m)
        assert len(q) == m
        r = len(q[0])
        for i, x in enumerate(q):
            np.testing.assert_array_equal(x.T, -x)
            for j, y in enumerate(q):
                np.testing.assert_array_equal(x.T @ y + y.T @ x, 2 * (i == j) * np.eye(r))
        w, a, b = banks(m, r)
        for x in a:
            assert nominal_width(x) == r
            assert np.linalg.matrix_rank(w + x) == r
        assert nominal_width(joint(w, a)) == r
        assert nominal_width(joint(w, b)) == (m + 1) * r
        z = np.linspace(-0.75, 1.25, m + 1)
        k = np.vstack([c * np.eye(r) for c in z])
        x, y = [joint(w, h) @ k for h in (a, b)]
        np.testing.assert_allclose(x.T @ x, y.T @ y, atol=1e-12)


def test_odd_rank_obstruction_polynomials():
    rng = np.random.default_rng(802)
    for r in (1, 3, 5):
        w = np.eye(10)[:, :5]
        m = rng.normal(size=(5, r)) @ rng.normal(size=(r, 5))
        roots = np.linalg.eigvals(m)
        root = next(z.real for z in roots if abs(z.imag) < 1e-9 and abs(z.real) > 1e-8)
        v = w @ (np.eye(5) - m / root)
        t = np.eye(10)[:, 5 : 5 + r] @ rng.normal(size=(r, 5))
        assert nominal_width(v) < 5 and nominal_width(w - t / root) == 5


def test_heterogeneous_spectra():
    from src.spectral import parity_audit

    for ranks in ([1], [1, 1, 1, 1], [2], [2, 4, 6, 8], [1, 4], [1, 2, 5, 7], [3, 3, 3], [3, 2, 4, 7]):
        for d in [sum(ranks), sum(ranks) + 3]:
            result = parity_audit(ranks, d)
            assert result["widths"][1] - result["widths"][0] == sum(ranks) - int(
                any(k % 2 for k in ranks)
            )


def test_zero_output_and_shared_initial_factor():
    from src.spectral import output_zero, seven

    for i, x in enumerate(seven()):
        np.testing.assert_array_equal(x.T, -x)
        for j, y in enumerate(seven()):
            np.testing.assert_array_equal(x.T @ y + y.T @ x, 2 * (i == j) * np.eye(8))
    for m, d, k in [(1, 16, 1), (2, 20, 1), (4, 64, 1), (5, 128, 2), (7, 16, 1)]:
        series = output_zero(m=m, d=d, repeats=k, steps=8)
        assert series["gram_max"] < 1e-11
        assert series["timeline"][1]["widths"] == [d, d]
        assert series["timeline"][-1]["widths"] == [d, d + 8 * m * k]
        assert series["timeline"][0]["fit"] > series["timeline"][-1]["fit"]
