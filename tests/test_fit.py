"""Algebraic checks use direct loops or orthogonal projections as independent references."""

import pytest

torch = pytest.importorskip("torch")
from src.online import fold_layer
from src.readout import add_moments, normalise, rows
from value_frames import Values, fit


def frame(h, d, dtype=torch.float64):
    z = 0.03 * torch.randn(1, h, d, d, dtype=dtype) + torch.eye(d, dtype=dtype)
    return Values.create(z, torch.randn(1, h, 1, d, dtype=dtype) * 0.05)


@pytest.mark.parametrize("group", [1, 2, 5])
def test_no_hidden_translation(group):
    torch.manual_seed(449)
    n, b, h, d = 17, 3, 4, 7
    v = torch.randn(b, h, n, d, dtype=torch.float64)
    bank = [frame(h, d) for _ in range(4)]
    seq = [(j * 5 + 1) % 4 for j in range(n)]
    code = torch.cat(
        [bank[a].encode(0, None, None, v[:, :, j : j + 1])[-1] for j, a in enumerate(seq)], 2
    )
    p = torch.randn(b, h * group, 6, n, dtype=torch.float64).softmax(-1)
    for a, f in enumerate(bank):
        got = f.decode(0, p @ code.repeat_interleave(group, 1))
        want = p @ torch.cat(
            [f.rebase(bank[s]).read(v[None, :, :, j : j + 1])[0] for j, s in enumerate(seq)], 2
        ).repeat_interleave(group, 1)
        torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)
        for s in bank:
            through = s.rebase(bank[0]).read(bank[0].rebase(f).read(v[None]))
            torch.testing.assert_close(through, s.rebase(f).read(v[None]), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("g", [1, 4])
def test_fold_with_repeated_heads(g, has_bias):
    torch.manual_seed(160)
    h, d, m = 3, 5, 11
    rand = lambda *shape: torch.randn(*shape, dtype=torch.float64)
    f = frame(h, d)
    wv, wo = rand(h * d, m), rand(m, h * g * d)
    bv, bo = (rand(h * d), rand(m)) if has_bias else (None, None)
    (a, c), (o, e) = fold_layer(wv, bv, wo, bo, f.mat[0], f.bias[0], f.inv[0], g)
    x = rand(2, 4, m)
    v = torch.nn.functional.linear(x, wv, bv).reshape(2, 4, h, d).transpose(1, 2)
    code = f.encode(0, None, None, v)[-1].transpose(1, 2).reshape(2, 4, h * d)
    torch.testing.assert_close(code, torch.nn.functional.linear(x, a, c))
    z = rand(2, 4, h * g * d)
    out = f.decode(0, z.view(2, 4, h * g, d).transpose(1, 2)).transpose(1, 2).reshape_as(z)
    torch.testing.assert_close(
        torch.nn.functional.linear(out, wo, bo), torch.nn.functional.linear(z, o, e)
    )


def test_whitened_singular_decrements():
    torch.manual_seed(785)
    n, d = 96, 8
    x = torch.randn(1, n, d, dtype=torch.float64) @ torch.diag(
        torch.logspace(-1, 1, d, dtype=torch.float64)
    )
    y = x + 0.4 * torch.randn_like(x) + 0.1 * (x @ torch.randn(1, d, d, dtype=torch.float64))
    m = torch.rand(1, n, 1, dtype=torch.float64)
    moments = {}
    add_moments(moments, 0, x, y, m)
    obs = normalise(moments, 1)
    r = x - m @ ((m.mT @ x) / (m.mT @ m))
    reg = 0.05 * (r.square().sum() / d)
    costs = []
    for rank in range(d + 1):
        w, b, s = fit(obs, rank=rank, cap=None)
        w = w.double()[0]
        delta = w - torch.eye(d, dtype=w.dtype)
        residual = x @ w + m @ b.double()[0] - y
        assert torch.linalg.matrix_rank(delta, tol=1e-6).item() <= rank
        assert (m.mT @ residual).abs().max() < 1.0e-4
        costs.append(((residual.square().sum() + reg * delta.square().sum()) / m.square().sum()).item())
    torch.testing.assert_close(
        -torch.tensor(costs, dtype=torch.float64).diff(), s[0, 0].double().square(), rtol=5e-5, atol=2e-6
    )
    bounded, b, _ = fit(obs, rank=3, cap=0.03)
    assert torch.linalg.matrix_norm(bounded - torch.eye(d), ord=2).max() <= 0.030001
    assert torch.linalg.cond(bounded).max() <= 1.03 / 0.97 + 1e-5


@pytest.mark.parametrize("reverse", [False, True])
def test_foreign_attention_reads(reverse):
    torch.manual_seed(17)
    b, h, g, d, t = 2, 3, 4, 7, 12
    teacher, visitor = torch.randn(2, 2, b, h, t, d)
    pos = torch.tensor([2, 6, 11])
    cut = torch.tensor([2, 4, 7])
    q = torch.randn(b, h * g, len(pos), d)
    x, y, m = rows(q, teacher, visitor, pos, cut, reverse)
    f = frame(h, d, torch.float32)
    for j in range(b):
        for i in range(h):
            for a in range(g):
                for u, (end, c) in enumerate(zip(pos, cut)):
                    query = q[j, i * g + a, u]
                    k, v = teacher[:, j, i, : end + 1]
                    kv, vv = visitor[:, j, i, :c]
                    mix = torch.cat([kv, k[c:]])
                    weights = (mix @ query / d**0.5).softmax(0)
                    gold = (k @ query / d**0.5).softmax(0) @ v
                    w, z, iv = f.mat[0, i], f.bias[0, i, 0], f.inv[0, i]
                    prefix = (vv - z) @ iv if reverse else vv @ w + z
                    diff = weights @ torch.cat([prefix, v[c:]]) - gold
                    idx = (j * g + a) * len(pos) + u
                    check = x[i, idx] @ w + m[i, idx] * z - y[i, idx]
                    torch.testing.assert_close(
                        check, -diff @ w if reverse else diff, atol=2e-6, rtol=2e-6
                    )
                    torch.testing.assert_close(m[i, idx, 0], weights[:c].sum())
