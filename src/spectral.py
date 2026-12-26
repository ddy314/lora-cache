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
