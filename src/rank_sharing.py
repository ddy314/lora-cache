"""Construct the common basis in the shared-rank theorem, without a prescribed anchor.

Each A[i] describes the linear part of an invertible map from a reference
coordinate system to expert i. The input matrices operate on rows at inference.
The construction selects independent columns on which B agrees with each A[i].
"""

import numpy as np


def rank_witness(transfers, budgets, tol=1e-10):
    """Return h and M_i = B^{-1} A_i certifying the universal bound.

    A rejected budget only fails the universal test. A special family can still
    have a cheaper realization. No bound on the condition of this basis is imposed.
    """
    a = np.asarray(transfers, dtype=np.float64)
    if a.ndim != 3 or len(a) < 2 or not a.shape[1] or a.shape[1] != a.shape[2]:
        raise ValueError("Expected at least two square matrices of equal size")
    d = a.shape[-1]
    if not np.isfinite(a).all() or not 0 < tol < 1 or np.min(np.linalg.svdvals(a)) <= tol:
        raise ValueError("Expected finite, numerically invertible matrices and a positive tolerance")
    k = np.asarray(budgets)
    if k.shape != (len(a),) or k.dtype.kind not in "iu" or np.any(k < 0):
        raise ValueError("Use a nonnegative integer budget per expert")
    _, s, vt = np.linalg.svd((a[1:] - a[0]).reshape(-1, d), full_matrices=False)
    h = int(np.count_nonzero(s > tol))
    reserve = [max(0, h - int(q)) for q in k]
    if sum(reserve) > h:
        raise ValueError("Insufficient for the universal guarantee")
    x = vt[h:].T.copy()
    y = a[0] @ x
    schedule = [i for i, n in enumerate(reserve) for _ in range(n)]
    for i in schedule + [0] * (h - len(schedule)):
        # Choose a unit normal to the domain and pull back a unit normal
        # to the current image. Their signed sum avoids both hyperplanes.
        u = np.linalg.qr(x, mode="complete").Q[:, -1]
        v = a[i].T @ np.linalg.qr(y, mode="complete").Q[:, -1]
        v /= np.linalg.norm(v)
        v = u + v if u @ v >= 0 else u - v
        v /= np.linalg.norm(v)
        x = np.column_stack((x, v))
        y = np.column_stack((y, a[i] @ v))
    b = np.linalg.solve(x.T, y.T).T
    return h, np.linalg.solve(b, a)
