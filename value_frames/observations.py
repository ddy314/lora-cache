"""Align attention reads in both directions with one linear least-squares problem."""

import torch


def rows(query, native, foreign, pos, cut, reverse):
    # query [batch, query-heads, probe count, width], cache [2, batch, KV heads, time, width].
    b, h, t, d = native[0].shape
    q = query.reshape(b, h, -1, d).float()
    g = query.shape[1] // h
    idx = torch.arange(t, device=q.device)
    past = (idx < cut[:, None]).repeat(g, 1)
    seen = (idx <= pos[:, None]).repeat(g, 1)

    def score(k):
        return ((q @ k.float().mT) * (d**-0.5)).masked_fill(~seen, -torch.inf)

    scores = score(native[0])
    teacher = scores.softmax(-1) @ native[1].float()
    mixed = torch.where(past, score(foreign[0]), scores).softmax(-1)
    pa = mixed * past
    z = pa @ foreign[1].float()
    required = teacher - (mixed - pa) @ native[1].float()
    # Reverse reads use the pulled-back residual, i.e. multiply the error by M.
    x, y = (required, z) if reverse else (z, required)

    def flatten(v):
        return v.transpose(0, 1).flatten(1, 2)

    return flatten(x), flatten(y), flatten(pa.sum(-1, keepdim=True))


def add_moments(table, i, x, y, m):
    # Accumulate both directions in doubles. Means use the actual prefix mass.
    x, y, m = (z.double() for z in (x, y, m))
    updates = dict(x=m.mT @ x, y=m.mT @ y, xx=x.mT @ x, xy=x.mT @ y, yy=y.mT @ y, mm=m.mT @ m)
    for key, val in updates.items():
        if (key, i) not in table:
            table[key, i] = val
        else:
            table[key, i] += val


def normalise(table, n):
    return {
        key: torch.stack([table[key, i] / table["mm", i] for i in range(n)]).cpu()
        for key in ("x", "y", "xx", "xy", "yy")
    }
