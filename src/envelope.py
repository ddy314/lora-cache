"""Sharp one-head response and softmax KL bounds in the paper."""

import math

import numpy as np


def _maximum(mass, logit, value, diameter):
    if not (0 <= mass <= 1) or not all(math.isfinite(x) and x >= 0 for x in (logit, value, diameter)):
        raise ValueError("Invalid bounds")
    if mass == 0 or logit == 0:
        return mass * value, 0.0, 0.0
    # Keep z - 1 and exp(u) - 1 separate for very small perturbations.
    plus, minus = math.expm1(logit), -math.expm1(-logit)
    spread = plus + minus
    t = mass * plus
    if diameter and mass < 1:
        # x = Lb - 1 + vc(b-a)/D. If x overflows, its square root
        # can still be finite, so compute the two roots separately.
        c = 1 - mass
        x = c * plus + c * spread * (value / diameter)
        if math.isfinite(x):
            t = min(t, x / (math.sqrt(1.0 + x) + 1))
        else:
            other = math.sqrt(c * spread) * (math.sqrt(value) / math.sqrt(diameter))
            t = min(t, math.hypot(math.sqrt(1 + c * plus), other) - 1)
    elif mass == 1:
        t = 0.0
    upper = min(mass, (t + mass * minus) / spread)
    tv = upper * ((plus - t) / (1 + t))
    return value * ((mass + t) / (1 + t)) + diameter * tv, t, upper


def extremum(mass, logit, value, diameter):
    """Return the sharp read error and one extremizing normalizer. exp(logit) must fit."""
    bound, offset, _ = _maximum(mass, logit, value, diameter)
    return bound, 1.0 + offset


def witness(mass, logit, value, diameter):
    """A three-row construction. The final two rows are foreign."""
    bound, _, upper = _maximum(mass, logit, value, diameter)
    p = np.array([1 - mass, mass - upper, upper])
    q = p * np.array([1.0, math.exp(-logit), math.exp(logit)])
    q /= q.sum()
    v = np.array([0.0, 0.0, diameter])
    delta = np.array([0.0, value, value])
    return bound, p, q, v, delta


def softmax_kl(omega):
    """Sharp KL(replay || live) bound given the range of the logit change."""
    if not math.isfinite(omega) or omega < 0:
        raise ValueError("The range must be finite and nonnegative")
    if omega < 0.01:
        x = omega * omega
        return x * (1 / 8 + x * (-1 / 576 + x / 25920))
    log_a = omega + math.log(-math.expm1(-omega)) - math.log(omega)
    return log_a + math.expm1(-log_a)
