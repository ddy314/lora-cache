"""Independent, CPU-only constructions for shared attention width."""

from functools import reduce

import numpy as np


def design(m):
    """Real orthogonal design with m directions and order 2**(m-1)."""
    if m < 1:
        raise ValueError("At least one direction is required")
    i = np.eye(2)
    z = np.diag([1.0, -1.0])
    j = np.array([[0.0, -1.0], [1.0, 0.0]])
    return [np.eye(1 << (m - 1))] + [
        reduce(np.kron, [z] * k + [j] + [i] * (m - 2 - k)) for k in range(m - 1)
    ]


def skew_design(m):
    """Orthogonal, skew and pairwise anticommuting real matrices."""
    if m < 1:
        raise ValueError("At least one direction is required")
    if m <= 2:
        return design(m + 1)[1:]
    x = np.array([[0.0, 1.0], [1.0, 0.0]])
    j = np.array([[0.0, -1.0], [1.0, 0.0]])
    return [*design(m)[1:], reduce(np.kron, [x] + [np.eye(2)] * (m - 3) + [j])]


def banks(m=4, d=64, scale=0.4, *, transverse=False):
    """Same right Grams of all combinations, different joint column spans."""
    q = design(m) if transverse else skew_design(m)
    r = len(q[0])
    if r > d:
        raise ValueError("Head width must cover the design")
    eye = np.eye(d + m * r)
    w = eye[:, :d]
    e = [eye[:, d + i * r : d + (i + 1) * r] for i in range(m)]
    v = np.eye(d)[:, :r]
    base = e[0] if transverse else w @ v
    shared = np.stack([scale * base @ a @ v.T for a in q])
    separate = np.stack([scale * u @ v.T for u in e])
    return w, shared, separate


def gradient_path(targets, initial, step=0.3, decay=0.01):
    """Simultaneous gradient descent on a regularized factored quadratic."""
    m, n, _ = targets.shape
    b = np.repeat(initial[None], m, axis=0)
    a = np.zeros((m, n, b.shape[-1]))
    while True:
        x = a @ b.swapaxes(-1, -2)
        yield x
        residual = x - targets
        a, b = (
            (1 - step * decay) * a - step * residual @ b,
            (1 - step * decay) * b - step * residual.swapaxes(-1, -2) @ a,
        )


def joint(w, changes, base=True):
    rows = [w] if base else []
    return np.concatenate([*rows, *(w + x for x in changes)], axis=1)


def nominal_width(x, tolerance=1e-9):
    return int(np.linalg.matrix_rank(x, tol=tolerance))


def residual_tail(w, changes, b):
    """Least squared error with exact base decode and b additional coordinates."""
    u, _ = np.linalg.qr(w, mode="reduced")
    y = np.concatenate(changes, axis=1)
    s = np.linalg.svd(y - u @ (u.T @ y), compute_uv=False)
    return float(np.sum(s[b:] ** 2))


def witness(table, code):
    """Two probability vectors with identical pooled code, maximal l2 split before normalization."""
    if len(table) != len(code):
        raise ValueError("unaligned rows")
    a = np.column_stack([np.ones(len(code)), code])
    u, s, _ = np.linalg.svd(a, full_matrices=True)
    k = int(np.sum(s > max(a.shape) * np.spacing(s[0])))
    if k == len(code):
        raise ValueError("no dependency")
    z = u[:, k:]
    left = np.linalg.svd(z.T @ table, full_matrices=False)[0][:, 0]
    d = z @ left
    p, q = np.maximum(d, 0), np.maximum(-d, 0)
    return p / p.sum(), q / q.sum()


def audit(*, transverse=False):
    rng = np.random.default_rng(2307)
    m, d = 4, 64
    w, a, b = banks(m, d, transverse=transverse)
    width = d + (1 << (m - 1)) if transverse else d
    r = 1 << (m - 1)
    options = rng.normal(size=(96, m + 1))

    def matrices(bank, coeffs):
        return coeffs[:, 0, None, None] * w + np.einsum("cm,mij->cij", coeffs[:, 1:], bank)

    def discrepancies(aa, bb, coeff):
        x, y = matrices(aa, coeff), matrices(bb, coeff)
        gram = lambda z: z.swapaxes(-1, -2) @ z
        return np.max(abs(gram(x) - gram(y))), np.max(
            abs(np.linalg.svd(x, compute_uv=False) - np.linalg.svd(y, compute_uv=False))
        )

    dh, ds = discrepancies(a, b, options)
    assert dh < 1e-12 and ds < 1e-12
    init = rng.normal(scale=0.09, size=(d, r)) if transverse else np.eye(d)[:, :r]
    timeline = []
    for t, (x, y) in enumerate(zip(gradient_path(a, init), gradient_path(b, init))):
        gh, gs = discrepancies(x, y, options[:8])
        assert gh < 1e-11 and gs < 1e-11
        if t in (0, 1, 2, 4, 8, 16, 32, 64):
            ra, rb = nominal_width(joint(w, x)), nominal_width(joint(w, y))
            assert (ra, rb) == ((d, d) if t == 0 else (width, d + m * r))
            assert gh < 1e-11 and gs < 1e-11
            timeline.append(dict(t=t, aligned=ra, disjoint=rb, gram=gh, sv=gs))
        if t == 64:
            break
    tails = []
    for k in range(m * r + 1):
        ca, cb = (residual_tail(w, v, k) for v in (a, b))
        np.testing.assert_allclose(
            [ca, cb], [0.16 * m * max(0, r - k) if transverse else 0, 0.16 * (m * r - k)], atol=1e-12
        )
        tails.append([k, ca, cb])
    x = rng.normal(size=(135, len(w)))
    table = x @ joint(w, b)
    code = x @ np.linalg.qr(joint(w, a), mode="reduced")[0][:, :width]
    p, q = witness(table, code)
    delta = np.max(abs((p - q) @ code))
    gap = np.max(np.linalg.norm(((p - q) @ table).reshape(m + 1, d), axis=1))
    floor = np.linalg.svd(table - table.mean(0), compute_uv=False)[width] / np.sqrt(len(table) * (m + 1))
    assert delta < 1e-11 and gap / 2 >= floor > 0
    return dict(
        m=m,
        d=d,
        r=r,
        gram=dh,
        sv=ds,
        timeline=timeline,
        tails=tails,
        no_anchor=[nominal_width(joint(w, z, False)) for z in (a, b)],
        equal_code=delta,
        half_separation=gap / 2,
        lower_bound=floor,
    )


def extremal(ranks, d=None, scale=0.4):
    """Extremal equal-spectrum banks for arbitrary positive ranks and d >= sum(ranks).

    The even components use disjoint planar rotations inside W, or orthogonal
    copies outside it. All odd components share one outside coordinate in
    the first bank and one right direction in the second.
    """
    ranks = tuple(ranks)
    if not ranks or min(ranks) < 1:
        raise ValueError("Every update needs positive rank")
    total = sum(ranks)
    d = total if d is None else d
    if d < total or scale <= 0:
        raise ValueError("Choose d >= sum(ranks) and positive scale")
    eye = np.eye(d + total)
    w = eye[:, :d]
    a = np.zeros((len(ranks), d + total, d))
    b = np.zeros_like(a)
    first_odd = next((sum(ranks[: i + 1]) - 1 for i, r in enumerate(ranks) if r % 2), None)
    start = 0
    for i, r in enumerate(ranks):
        t = r - r % 2
        end = start + t
        for j in range(start, end, 2):
            a[i, j, j + 1] = -scale
            a[i, j + 1, j] = scale
        b[i, d + start : d + end, start:end] = scale * np.eye(t)
        if r % 2:
            a[i, d, end] = scale
            b[i, d + end, first_odd] = scale
        start += r
    return w, a, b


def parity_audit(ranks=(1, 2, 3, 8, 16), d=64):
    w, a, b = extremal(ranks, d)
    n = len(ranks)
    rng = np.random.default_rng(317)
    pairs = rng.normal(size=(96, n + 1))
    mixture = lambda u: pairs[:, 0, None, None] * w + np.einsum("cm,mij->cij", pairs[:, 1:], u)
    x, y = map(mixture, [a, b])
    sv = np.max(abs(np.linalg.svd(x, compute_uv=False) - np.linalg.svd(y, compute_uv=False)))
    gram = np.max(abs(x.swapaxes(1, 2) @ x - y.swapaxes(1, 2) @ y))
    np.testing.assert_array_equal(np.linalg.matrix_rank(a), ranks)
    np.testing.assert_array_equal(np.linalg.matrix_rank(b), ranks)
    assert sv < 1e-11
    if sum(i % 2 for i in ranks) < 2:
        assert gram < 1e-11
    else:
        assert gram > 1e-4
    widths = [nominal_width(joint(w, z)) for z in (a, b)]
    assert widths == [d + int(any(r % 2 for r in ranks)), d + sum(ranks)]
    return dict(ranks=list(ranks), d=d, widths=widths, sv=sv, gram=gram)


def seven():
    """Seven skew orthogonal generators of order eight."""
    i = np.eye(2)
    x = i[::-1]
    z = np.diag([1.0, -1.0])
    j = np.array([[0.0, -1.0], [1.0, 0.0]])
    return [
        reduce(np.kron, factors)
        for factors in ((j, j, j), (j, i, x), (j, i, z), (x, j, i), (z, j, i), (i, x, j), (i, z, j))
    ]


def output_zero(m=4, d=64, repeats=1, steps=64, step=0.3, decay=0.04, scale=0.4):
    """All adapters start from the same input factor and a zero output factor.

    Iterate the full ambient gradients independently, without using the scalar
    recurrence in the proof. Test the coefficients of the entire Gram polynomial.
    """
    r = 8 * repeats
    if not (
        1 <= m <= 7 and 2 * r <= d and 0 < step < 1 / (1 + decay) and 0 < scale <= 2 * np.sqrt(decay)
    ):
        raise ValueError("Parameters outside the stated construction")
    w = np.eye(d + m * r)[:, :d]
    v = np.eye(d)[:, :r]
    q = [np.kron(np.eye(repeats), y) for y in seven()]
    # Common factor uses a base block disjoint from the output support.
    u0 = w[:, r : 2 * r]
    initial = np.stack([u0] * m)
    inside = np.stack([w @ v @ y for y in q[:m]])
    outside = np.eye(len(w))[:, d:].T.reshape(m, r, -1).transpose(0, 2, 1)
    targets = [scale / np.sqrt(2) * (initial + y) @ v.T for y in (inside, outside)]
    # Starting the transposed problems with a zero left factor is the same
    # update in the row convention used in the paper.
    paths = [gradient_path(t.swapaxes(-1, -2), u0, step, decay) for t in targets]
    records = []
    worst = 0.0
    for t, (x, y) in enumerate(zip(*paths, strict=True)):
        a, b = x.swapaxes(-1, -2), y.swapaxes(-1, -2)

        def gram_poly(z):
            full = np.concatenate((w[None], z), axis=0)
            part = full[:, None].swapaxes(-1, -2) @ full[None]
            return part + part.swapaxes(0, 1)

        err = float(np.max(np.abs(gram_poly(a) - gram_poly(b))))
        worst = max(worst, err)
        assert err < 1e-11
        if t == 0 or t == steps or t & (t - 1) == 0:
            widths = [nominal_width(joint(w, z)) for z in (a, b)]
            assert widths == [d, d + (m * r if t >= 2 else 0)]
            losses = np.array([np.sum((z - f) ** 2) * 0.5 for z, f in zip([a, b], targets, strict=True)])
            np.testing.assert_allclose(*losses, atol=1e-12)
            records.append(dict(t=t, widths=widths, fit=float(losses[0])))
        if t == steps:
            break
    return dict(
        m=m, r=r, d=d, step=step, decay=decay, scale=scale, steps=steps, gram_max=worst, timeline=records
    )
