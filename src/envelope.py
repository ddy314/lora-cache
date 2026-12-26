"""Sharp one-head response envelope for perturbations confined to a subset."""

import math

import numpy as np


def extremum(mass, logit, value, diameter):
    """Return (worst Euclidean read error, extremizing normalizer) in real arithmetic."""
    if not (0 <= mass <= 1) or min(logit, value, diameter) < 0:
        raise ValueError("Invalid bounds")
    if mass == 0 or logit == 0:
        return mass * value, 1.0
    a, b = math.exp(-logit), math.exp(logit)
    c = 1 - mass
    low, high = c + mass * a, c + mass * b
    if diameter == 0:
        return value * mass * b / high, high
    extra = value * c * (b - a) / diameter

    def branch(u, v, left, right):
        z = min(right, max(left, math.sqrt(u * v + extra)))
        tv = (z - u) * (v - z) / (z * (b - a))
        return value * (1 - c / z) + diameter * tv, z

    return max(branch(a, high, low, 1.0), branch(low, b, 1.0, high))


def witness(mass, logit, value, diameter):
    """A three-row construction. The final two rows are foreign."""
    bound, z = extremum(mass, logit, value, diameter)
    a, b = math.exp(-logit), math.exp(logit)
    upper = 0.0 if logit == 0 else min(mass, max(0.0, (z - 1 + mass * (1 - a)) / (b - a)))
    p = np.array([1 - mass, mass - upper, upper])
    q = p * np.array([1.0, a, b])
    q /= q.sum()
    v = diameter * (q > p).astype(float)
    delta = np.array([0.0, value, value])
    return bound, p, q, v, delta
