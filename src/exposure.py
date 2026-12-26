"""Attention measurements at replay hidden states. The live cache is never used as an oracle."""

import torch

FEATURES = ["initial", "foreign", "foreign_mixed", "tv", "energy", "keys", "raw", "frame"]


def exposure(d, rows, states, who, bank, blocks, queries, t):
    """Return per-conversation means over layers, query heads and scored positions."""
    target = states[who]
    b = len(rows)
    start = blocks[-1][1]
    length = target.span
    cue = rows[0].prefix
    counts = torch.tensor([x.probes[t - 1] for x in rows], device=d.device)
    n = max(x.probes[t - 1] for x in rows)
    step = torch.arange(n, device=d.device)
    col = torch.arange(length, device=d.device)
    counted = (step < counts[:, None]).repeat(1, d.g)
    seen = (col <= start + cue - 1 + step[:, None]).repeat(d.g, 1)
    mask = target.valid[:, None, None, :length] & seen
    foreign = torch.zeros(length, dtype=torch.bool, device=d.device)
    transfers = {s: bank[who].rebase(bank[s]) for s in states if s != who}
    for s, j, k in blocks:
        if s != who:
            foreign[j:k] = True
    first = blocks[0][2]
    totals = torch.zeros(b, len(FEATURES), device=d.device)
    for layer in range(d.n):
        q = queries[layer][:, :, cue - 1 : cue - 1 + n].reshape(b, d.h, d.g * n, d.d).float() * (
            d.d**-0.5
        )
        k, v = target.kv[layer, :, :, :, :length].float()
        ck, cv, cf = k.clone(), v.clone(), v.clone()
        for s, j, end in blocks:
            if s == who:
                continue
            source = states[s].kv[layer, :, :, :, j:end]
            ck[:, :, j:end] = source[0]
            cv[:, :, j:end] = source[1]
            cf[:, :, j:end] = source[1].float() @ transfers[s].mat[layer] + transfers[s].bias[layer]
        p = (q @ k.mT).masked_fill(~mask, -torch.inf).softmax(-1)
        mixed = (q @ ck.mT).masked_fill(~mask, -torch.inf).softmax(-1)
        ref = p @ v
        sq = lambda z: z.square().sum(-1)
        values = [
            p[..., :first].sum(-1),
            (p * foreign).sum(-1),
            (mixed * foreign).sum(-1),
            0.5 * (p - mixed).abs().sum(-1),
            sq(ref),
            sq(mixed @ v - ref),
            sq(mixed @ cv - ref),
            sq(mixed @ cf - ref),
        ]
        totals += (torch.stack(values, -1) * counted[:, None, :, None]).sum((1, 2))
    means = totals / (d.n * d.h * d.g * counts[:, None])
    return [dict(zip(FEATURES, val)) for val in means.tolist()]
