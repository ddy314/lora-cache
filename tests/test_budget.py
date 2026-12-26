"""Exact optimization over rank choices, including the effect of radial clipping."""

import itertools

import pytest

torch = pytest.importorskip("torch")
from value_frames import RankMenu, fit
from value_frames.budget import directions, optimum


@pytest.mark.parametrize("cap", range(11))
def test_integer_program_matches_exhaustive(cap):
    values = [[0, 1.0, 0.5, 1.3], [0, 0.8, 3.5, 0.4], [0, 0.2, 0.6, 1.6]]
    best = max(
        (sum(values[i][s] for i, s in enumerate(r)), -sum(r))
        for r in itertools.product(range(4), repeat=3)
        if sum(r) <= cap
    )
    plan = optimum(values, cap)
    assert (sum(values[i][s] for i, s in enumerate(plan)), -sum(plan)) == best


def test_cost_accounts_for_repeated_queries():
    assert directions(64, 16, 16, 7) == 6
    assert directions(32, 31, 8, 7) == 1
    with pytest.raises(ValueError):
        directions(32, 33, 2, 1)
    with pytest.raises(ValueError):
        optimum([[0]], -1)


def synthetic():
    torch.manual_seed(7321)
    x = torch.randn(3, 4, 29, 8, dtype=torch.float64)
    y = x + torch.randn(3, 4, 29, 8, dtype=torch.float64) * 1.7
    m = torch.rand(3, 4, 29, 1, dtype=torch.float64)
    norm = m.mT @ m
    mom = {
        k: a / norm
        for k, a in dict(x=m.mT @ x, y=m.mT @ y, xx=x.mT @ x, xy=x.mT @ y, yy=y.mT @ y).items()
    }
    return x, y, m, mom


@pytest.mark.parametrize("radius", [0.2, 0.97])
def test_actual_gain_and_selected_maps(radius):
    x, y, m, mom = synthetic()
    menu = RankMenu(mom, max_head_rank=5, radius=radius)
    lam = (mom["xx"] - mom["x"].mT @ mom["x"]).diagonal(dim1=-2, dim2=-1).mean(-1) * 0.05

    def cost(mat, bias):
        resid = x @ mat.double() + m @ bias.double() - y
        return resid.square().sum((-1, -2)) / m.square().sum((-1, -2)) + lam * (
            mat.double() - torch.eye(8)
        ).square().sum((-1, -2))

    costs = []
    for i in range(6):
        mat, bias, _ = fit(mom, i, cap=radius)
        costs.append(cost(mat, bias))
        cand = menu.choose(4 * i, balanced=True)
        torch.testing.assert_close(cand.values.mat, mat, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(cand.values.bias, bias, atol=1e-7, rtol=1e-7)
        torch.testing.assert_close(costs[0] - costs[i], menu.gains[..., i], atol=3e-6, rtol=3e-6)
    schedule = menu.choose([1, 6, 13])
    even = menu.choose([1, 6, 13], balanced=True)
    assert torch.all(schedule.ranks.sum(-1) <= torch.tensor([1, 6, 13]))
    assert torch.all(schedule.gains.sum(-1) >= even.gains.sum(-1) - 1.0e-9)
    actual = costs[0] - cost(schedule.values.mat, schedule.values.bias)
    torch.testing.assert_close(actual, schedule.gains, atol=3e-6, rtol=3e-6)
    for i, u in enumerate(schedule.ranks.tolist()):
        for j, k in enumerate(u):
            torch.testing.assert_close(actual[i, j], (costs[0] - costs[k])[i, j], atol=3e-6, rtol=3e-6)


def test_zero_menu_still_fits_intercepts():
    _, _, _, mom = synthetic()
    z = RankMenu(mom, max_head_rank=0).choose(8)
    assert z.ranks.sum() == 0
    mat, bias, _ = fit(mom, rank=0)
    torch.testing.assert_close(z.values.mat, mat)
    torch.testing.assert_close(z.values.bias, bias)
    with pytest.raises(ValueError):
        RankMenu(mom).choose([3, 4])
