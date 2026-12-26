"""Best affine shared-code errors for measured values, without fitting any method."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from src.records import emit


def empirical_width(blocks, extra):
    """Return total errors for unconstrained codes and codes preserving the base.

    Each block is one model's [n,d] value table. For the second problem the
    base columns must be in the common column space. The residual eigenvalues
    then give the cost for an arbitrary extra b columns (separate per head).
    """
    d = blocks[0].shape[1]
    f = np.column_stack(blocks).astype(np.float64)
    f -= f.mean(axis=0)
    x, y = f[:, :d], f[:, d:]
    # QR avoids solving a possibly ill-conditioned normal equation.
    q, r = np.linalg.qr(x, mode="reduced")
    if np.linalg.matrix_rank(r) != d:
        raise ValueError("the d-column base is rank deficient")
    floor = y - q @ (q.T @ y)
    raw = sum(float(np.square(v - blocks[0]).sum(dtype=np.float64)) for v in blocks[1:])
    out = dict(
        raw=raw, intensity=float(np.sum(y**2)), base_min=float(np.linalg.svd(r, compute_uv=False)[-1])
    )
    for name, features, offset in [("free", f, d), ("anchored", floor, 0)]:
        vals = np.linalg.eigvalsh(features.T @ features)[::-1]
        assert vals.min() > -1e-10 * vals.max()
        vals = vals.clip(min=0)
        budget = np.arange(vals.size) - offset
        out[name] = {str(b): float(vals[budget >= b].sum()) for b in extra}
        # Fewest extra columns for halving the unrepresented energy at width d.
        out[name + "_half"] = int(np.searchsorted(np.cumsum(vals[offset:]), vals[offset:].sum() / 2))
        if vals[offset:].sum() > 0:
            out[name + "_half"] += 1
    return out


def run(model):
    from safetensors import safe_open

    from src.tasks import experts

    names = ["base"] + experts(model)
    ranks = [
        json.loads((Path("tmp/models") / s / "adapter_config.json").read_text())["r"] for s in names[1:]
    ]
    root = Path("tmp/cal") / model
    with ExitStack() as stack:
        inputs = [
            [
                stack.enter_context(
                    safe_open(root / f"{s}_{i:03d}.safetensors", framework="pt", device="cpu")
                )
                for i in (16, 17)
            ]
            for s in names
        ]
        ids = [np.vstack([obj.get_tensor("ids").numpy() for obj in part]) for part in inputs]
        assert all(u.shape == (8, 512) and np.array_equal(u, ids[0]) for u in ids)
        nl, two, batch, nh, t, d = inputs[0][0].get_slice("kv").get_shape()
        assert (two, batch, t) == (2, 4, 512)
        extra = sorted({0, 1, 2, 4, 8, 16, 32, 64, d, 2 * d, sum(ranks)})
        stats = dict(
            model=model,
            experts=names,
            ranks=ranks,
            d=d,
            layers=nl,
            heads=nh,
            extra=extra,
            n=4096,
            sha256=hashlib.sha256(ids[0].tobytes()).hexdigest(),
            records=[],
        )
        for i in range(nl):
            blocks = [
                np.concatenate([obj.get_slice("kv")[i, 1].double().numpy() for obj in part])
                for part in inputs
            ]
            for k in range(nh):
                metrics = empirical_width([z[:, k].reshape(-1, d) for z in blocks], extra)
                stats["records"].append(dict(layer=i, head=k, **metrics))
            if i % 8 == 0:
                print(model, i + 1, nl, flush=True)
        emit(f"{model}/width.json", stats)
        for sub in [stats["records"][:nh], stats["records"][nh:]]:
            raw = sum(m["raw"] for m in sub)
            print(model, len(sub), "residual / raw, base exact, free")
            for key in ["anchored", "free"]:
                print(
                    key,
                    [
                        (b, round(sum(z[key][str(b)] for z in sub) / raw, 4))
                        for b in sorted({0, 8, sum(ranks), d})
                    ],
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    for model in p.parse_args().models:
        run(model)
