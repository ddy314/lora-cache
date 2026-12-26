"""A four-turn handoff and a matched-spectrum counterexample, in NumPy alone."""

import numpy as np

from src.spectral import audit


def handoff():
    rng = np.random.default_rng(2026)
    h = 8
    cache = np.empty((32, h))
    keys = np.empty_like(cache)
    used = 0
    frames = {}
    archive = []
    for who, count in [("tools", 13), ("search", 7), ("answer", 6), ("tools", 6)]:
        if who not in frames:
            frames[who] = (
                np.eye(h) + rng.normal(size=(h, 2)) @ rng.normal(size=(2, h)) * 0.03,
                rng.normal(size=h) * 0.2,
            )
        mat, bias = frames[who]
        old = cache[:used].copy()
        span = slice(used, used + count)
        values = rng.normal(size=(count, h))
        keys[span] = rng.normal(size=values.shape)
        cache[span] = np.linalg.solve(mat.T, (values - bias).T).T
        archive.append((values, who))
        used += count
        assert cache[: len(old)].tobytes() == old.tobytes()
        query = rng.normal(size=h)
        w = np.exp((keys[:used] @ query) / np.sqrt(h))
        w /= w.sum()
        actual = w @ cache[:used] @ mat + bias
        # Only this oracle has the writer history and private native values.
        translated = []
        for z, writer in archive:
            m, b = frames[writer]
            translated.append((z - b) @ np.linalg.solve(m, mat) + bias)
        expected = w @ np.vstack(translated)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
        print(f"{who:8}  {used:2d} rows   maximum pooled error {abs(actual - expected).max():.2g}")
    return cache


if __name__ == "__main__":
    handoff()
    result = audit()
    t = result["timeline"][-1]
    print(f"After {t['t']} updates the spectral discrepancy is {t['sv']:.3g}.")
    print(f"Minimum shared widths are {t['aligned']} and {t['disjoint']}.")
