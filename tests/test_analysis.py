import numpy as np

from analysis.statistics import paired, weights


def test_resample_clusters_with_multiplicity():
    seed = 9120
    labels = np.array([2, 2, 2, 1, 3, 3])
    w = weights(np.random.default_rng(seed), labels, 150)
    np.testing.assert_allclose(w.sum(1), 1.0)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_array_equal(w[:, 4], w[:, 5])
    np.testing.assert_allclose(paired(np.ones(6), labels), 1.0)
    rng = np.random.default_rng(seed)
    sampled = rng.multinomial(3, [1 / 3] * 3, size=150)
    x = np.arange(6.0)
    expected = []
    for k in sampled:
        batch = np.repeat(x, k[labels - 1])
        expected.append(batch.mean())
    np.testing.assert_allclose(w @ x, expected)


def test_pointwise_pairing_is_deterministic():
    d = np.array([1.0, 0.1, 0.8, -0.3, 0.55])
    l = paired(d)
    assert np.array_equal(l, paired(d))
    assert l[1] < l[0] < l[2]
    np.testing.assert_allclose(paired(-d), -l[[0, 2, 1]])


def test_read_and_history_are_complementary_interventions():
    from analysis.statistics import decompose_history

    # Rows exhibit a pure read effect, a pure history effect, then an interaction.
    parts = decompose_history([[7, 4, 7, 4], [7, 7, 4, 4], [5, 8, 7, 3]])
    np.testing.assert_array_equal(parts["total"], [3, 3, 2])
    np.testing.assert_array_equal(parts["read"], [3, 0, 0.5])
    np.testing.assert_array_equal(parts["history"], [0, 3, 1.5])
    np.testing.assert_array_equal(parts["total"], parts["history"] + parts["read"])
