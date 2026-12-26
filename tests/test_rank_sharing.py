import itertools

import numpy as np
import pytest

from src.rank_sharing import rank_witness


def certify(a, k, h):
    dim, m = rank_witness(a, k)
    assert dim == h
    assert np.all(np.linalg.matrix_rank(m - np.eye(a.shape[-1]), tol=1e-7) <= k)
    for i, j in itertools.permutations(range(len(a)), 2):
        np.testing.assert_allclose(
            np.linalg.solve(m[i], m[j]), np.linalg.solve(a[i], a[j]), atol=1e-8, rtol=1e-8
        )


@pytest.mark.parametrize("h", [0, 1, 5, 16])
@pytest.mark.parametrize("count", [2, 3, 5])
def test_sharp_uniform_rank_bound(h, count):
    d = 18
    a = np.broadcast_to(np.eye(d), (count, d, d)).copy()
    for i in range(count):
        a[i, :h, :h] *= i + 1
    k = h - h // count
    certify(a, [k] * count, h)
    if k:
        with pytest.raises(ValueError, match="universal"):
            rank_witness(a, [k - 1] * count)


@pytest.mark.parametrize("k", [[0, 8, 8], [3, 6, 7], [6, 6, 6], [10, 11, 9]])
def test_allotted_directions(k):
    rng = np.random.default_rng(568)
    a = np.eye(12)[None] + 0.12 * rng.normal(size=(3, 12, 8)) @ rng.normal(size=(8, 12))
    # Verify a common subspace in a general basis, with no identity among the A_i.
    certify(a, k, 8)


def test_individual_pair_budgets_do_not_determine_three_way_budget():
    a = np.stack([np.eye(16) * t for t in (1.0, 1.4, 1.8)])
    for i, j in itertools.combinations(range(3), 2):
        certify(a[[i, j]], [8, 8], 16)
    certify(a, [11, 11, 11], 16)
    with pytest.raises(ValueError, match="universal"):
        rank_witness(a, [10, 10, 10])


@pytest.mark.parametrize("bad", [[-1, 2], [0.5, 1.5], [2], [True, False]])
def test_bad_budgets(bad):
    a = np.stack([np.eye(2), 2 * np.eye(2)])
    with pytest.raises(ValueError, match="budget"):
        rank_witness(a, bad)
    with pytest.raises(ValueError, match="invertible"):
        rank_witness(a * 0, [1, 1])
