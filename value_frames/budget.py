"""Allocate a layer's finite rank budget to the KV heads that benefit most."""

from dataclasses import dataclass

import torch

from .core import Values, _whiten


def directions(ceiling, rank_v, rank_o, groups):
    """Number of directions that fit in V and O, including every query-head copy."""
    if not all(type(x) is int for x in (ceiling, rank_v, rank_o, groups)):
        raise ValueError("Ranks and groups must be integers")
    if min(rank_v, rank_o) < 0 or groups < 1 or ceiling < max(rank_v, rank_o, 1):
        raise ValueError("Invalid ceiling, adapter ranks or group count")
    return min(ceiling - rank_v, (ceiling - rank_o) // groups)


def optimum(gains, budget):
    """Maximize the sum of per-head gains including rank zero. Ties prefer lower total rank."""
    if type(budget) is not int or budget < 0 or not gains or any(not row for row in gains):
        raise ValueError("Expected a nonnegative budget and nonempty per-head lists")
    # Cost is the exact number of directions used on heads considered so far.
    scores = {0: 0.0}
    choices = []
    for row in gains:
        new, chosen = {}, {}
        for cost, score in scores.items():
            for k, gain in enumerate(row[: budget - cost + 1]):
                value = score + float(gain)
                if cost + k not in new or value > new[cost + k]:
                    new[cost + k] = value
                    chosen[cost + k] = k
        choices.append(chosen)
        scores = new
    # Reconstruct once, without copying a length-h partial plan at every edge.
    cost = max(scores, key=lambda c: (scores[c], -c))
    plan = []
    for chosen in reversed(choices):
        k = chosen[cost]
        plan.append(k)
        cost -= k
    return plan[::-1]


@dataclass
class Allocation:
    values: Values
    ranks: torch.Tensor
    gains: torch.Tensor


class RankMenu:
    """One spectral decomposition provides an independently clipped map at each rank.

    The returned matrices use the same normalized calibration moments, regularization
    rule and radial safeguard as fit. The optimization is exact over these candidates.
    """

    def __init__(self, moments, *, max_head_rank=8, ridge=0.05, radius=0.65):
        if type(max_head_rank) is not int or max_head_rank < 0 or not (0 < radius < 1 and ridge > 0):
            raise ValueError("Need a nonnegative head rank, positive ridge and 0 < radius < 1")
        x = moments["xx"]
        if x.ndim != 4 or x.shape[-2] != x.shape[-1] or min(x.shape) < 1:
            raise ValueError("Expected [layers, KV heads, d, d] moments")
        self.layers, self.heads, self.width, _ = x.shape
        self.k = min(max_head_rank, self.width)
        self.sx, self.sy, self.eye, _, _, _, self.chol, _, u, s, v = _whiten(moments, ridge, True)
        self.left = u[..., : self.k] * s[..., : self.k].unsqueeze(-2)
        self.right = v[..., : self.k, :]
        scale = [torch.ones_like(s[..., 0])]
        # Only the leading right subspace matters for the operator norm.
        left = torch.linalg.solve_triangular(self.chol.mT, self.left, upper=True)
        for k in range(1, self.k + 1):
            op = torch.linalg.matrix_norm(left[..., :k], ord=2)
            scale.append(1 / torch.clamp_min(op / radius, 1.0))
        self.scale = torch.stack(scale, -1)
        energy = torch.nn.functional.pad(s[..., : self.k].square().cumsum(-1), (1, 0))
        self.gains = (2 - self.scale) * self.scale * energy
        if not torch.isfinite(self.gains).all():
            raise ValueError("Nonfinite calibration gains")

    def choose(self, budget, *, balanced=False):
        """Choose ranks under a sum constraint, or split as evenly as possible."""
        caps = [budget] * self.layers if type(budget) is int else budget
        if (
            not isinstance(caps, (list, tuple))
            or len(caps) != self.layers
            or any(type(c) is not int or c < 0 for c in caps)
        ):
            raise ValueError("Supply a nonnegative integer or one integer per layer")
        ranks = []
        for i, (gains, cap) in enumerate(zip(self.gains.tolist(), caps, strict=True)):
            cap = min(self.k * self.heads, cap)
            if balanced:
                base, extra = divmod(cap, self.heads)
                r = [base + int((j - i) % self.heads < extra) for j in range(self.heads)]
            else:
                r = optimum(gains, cap)
            ranks.append(r)
        r = torch.tensor(ranks, device=self.chol.device, dtype=torch.long)
        kept = torch.arange(self.k, device=r.device) < r.unsqueeze(-1)
        factor = self.scale.gather(-1, r.unsqueeze(-1)).unsqueeze(-1)
        reduced = (self.left * kept.unsqueeze(-2)) @ self.right
        delta = torch.linalg.solve_triangular(self.chol.mT, reduced, upper=True) * factor
        mat = self.eye + delta
        bias = self.sy - self.sx @ mat
        gains = self.gains.gather(-1, r.unsqueeze(-1)).squeeze(-1)
        return Allocation(Values.create(mat.float(), bias.float()), r.cpu(), gains.cpu())
