"""Separate departures from a successful replay from repairs of an unsuccessful one."""

import numpy as np

from analysis.records import BASIC, EVIDENCE, METHODS, TASKS, N, load_table
from analysis.statistics import SEED, estimate, weights


def transitions(y, eos, methods):
    """One row per prompt, first column replay. 'Loss' and 'repair' are counts."""
    y = np.asarray(y)
    if y.ndim != 2 or y.shape != np.shape(eos) or y.shape[1] != len(methods):
        raise ValueError("Expected equally shaped binary task and termination matrices")
    if not np.isin(y, (0, 1)).all() or not np.isin(eos, (0, 1)).all() or methods[0] != "native":
        raise ValueError("Use binary outcomes with replay first")
    y = y.astype(bool)
    correct = y[:, 0]
    complete = np.asarray(eos)[:, 0].astype(bool)
    out = []
    for j, method in enumerate(methods):
        lost = correct & ~y[:, j]
        fixed = ~correct & y[:, j]
        assert int(fixed.sum()) - int(lost.sum()) == int(y[:, j].sum()) - int(correct.sum())
        out.append(
            dict(
                method=method,
                n=len(y),
                replay_pass=int(correct.sum()),
                method_pass=int(y[:, j].sum()),
                lost=int(lost.sum()),
                repaired=int(fixed.sum()),
                lost_after_replay_eos=int((lost & complete).sum()),
                repaired_after_replay_eos=int((fixed & complete).sum()),
                changed=int((lost | fixed).sum()),
            )
        )
    return out


def paired_outcomes(s, root=EVIDENCE):
    """Counts for each bank and a paired change in the probability of a different grade."""
    records = []
    changes = {}
    rng = np.random.default_rng(SEED)
    for j, task in enumerate(TASKS):
        k = "em" if task == "qa" else "score"
        data = s(k)[:, j]
        stop = s("eos")[:, j]
        for i, m in enumerate(s.models):
            records.extend(
                dict(model=m, task=task, metric=k, budget="main", **row)
                for row in transitions(data[i], stop[i], METHODS)
            )
        # Average over models before resampling a shared prompt. Keep each task separate.
        different = (data != data[:, :, :1]).mean(0)
        change = different[:, METHODS.index("frame")] - different[:, METHODS.index("raw")]
        changes[task] = estimate(change.mean(), weights(rng, np.arange(len(change))) @ change)
    for name in ("sql", "sql2", "base"):
        table = load_table("q7", "long-" + name, root)
        for budget, prefix in [(96, "short_"), (256, "")]:
            data, stop = [table[prefix + k].to_numpy().reshape(N, -1) for k in ("score", "eos")]
            methods = BASIC[: data.shape[1]]
            records.extend(
                dict(model="q7", task="sql", metric="score", budget=f"{name}-{budget}", **r)
                for r in transitions(data, stop, methods)
            )
    return records, changes


def conditional(s, *, clustered=False, seed=SEED):
    """Post-hoc changes in binary task success, conditioning on replay's grade.

    Models share the same prompt index. Resample within tasks, then recompute
    both numerator and denominator of each conditional probability.
    """
    rng = np.random.default_rng(seed)
    components = []
    replicates = []
    for j, task in enumerate(TASKS):
        metric = "em" if task == "qa" else "score"
        y = s(metric)[:, j]
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Binary task grades required")
        correct = y[:, :, :1]
        total = np.concatenate([correct * (1 - y), correct, (1 - correct) * y, 1 - correct], axis=-1)
        by_prompt = total.sum(0)
        components.append(by_prompt.sum(0))
        w = weights(rng, s.clusters[j] if clustered else np.arange(N))
        replicates.append((w @ by_prompt) * N)
    total = np.stack(components).sum(0)
    boot = np.stack(replicates).sum(0)
    result = {}
    for condition, counts, draws in zip(
        ("lost", "repaired"), np.split(total, 2), np.split(boot, 2, axis=1), strict=True
    ):
        if counts[-1] == 0 or (draws[:, -1] == 0).any():
            raise ValueError("Condition with no observations")
        rates = counts[:-1] / counts[-1]
        sampled = draws[:, :-1] / draws[:, [-1]]
        raw = METHODS.index("raw")
        frame = METHODS.index("frame")
        result[condition] = dict(
            n=int(counts[-1]),
            counts={k: int(counts[i]) for i, k in enumerate(METHODS)},
            rates={k: estimate(rates[i], sampled[:, i]) for i, k in enumerate(METHODS)},
            raw_minus_frame=estimate(rates[raw] - rates[frame], sampled[:, raw] - sampled[:, frame]),
        )
    return result


def budget_contrast(short, full, stop, databases):
    """SQL scores at two cuts of each generation. Columns are native, raw and frames."""
    before, after, stop = map(np.asarray, (short, full, stop))
    db = np.asarray(databases)
    n = db.size
    if not n or db.shape != (n,) or any(a.shape != (n, 3) for a in (before, after, stop)):
        raise ValueError("Expected one database and three paired outcomes per question")
    if not all(np.isin(a, (0, 1)).all() for a in (before, after, stop)):
        raise ValueError("Use binary execution grades and end-token flags")
    if ((before != after) & stop.astype(bool)).any():
        raise ValueError("An answer already at EOS cannot change at a later cut")
    before = before.astype(int)
    after = after.astype(int)
    intact = stop[:, 0].astype(bool)
    report = {}
    for group, mask in (("all", np.ones(n, bool)), ("ended", intact), ("capped", ~intact)):
        if not mask.any():
            continue
        x, y, clusters = before[mask], after[mask], db[mask]
        short_gap = x[:, 2] - x[:, 1]
        full_gap = y[:, 2] - y[:, 1]
        differences = np.column_stack((short_gap, full_gap, full_gap - short_gap))
        summary = dict(n=len(x), databases=len(np.unique(clusters)))
        summary["counts"] = {
            m: dict(
                short=int(x[:, j].sum()),
                full=int(y[:, j].sum()),
                gained=int((y[:, j] > x[:, j]).sum()),
                lost=int((y[:, j] < x[:, j]).sum()),
            )
            for j, m in enumerate(BASIC)
        }
        a, b = summary["counts"]["raw"], summary["counts"]["frame"]
        assert differences[:, 2].sum() == (b["gained"] - b["lost"]) - (a["gained"] - a["lost"])
        for unit, labels in (("question", np.arange(len(x))), ("database", clusters)):
            sample = weights(np.random.default_rng(SEED), labels) @ differences
            summary[unit] = {
                k: estimate(differences[:, j].mean(), sample[:, j])
                for j, k in enumerate(("gap96", "gap256", "change"))
            }
        report[group] = summary
    assert sum(v["n"] for k, v in report.items() if k != "all") == n
    return report


def sql_budget(root=EVIDENCE):
    report, rows = {}, []
    for reader in ("sql", "sql2"):
        tab = load_table("q7", "long-" + reader, root)
        cols = [tab[key].to_numpy().reshape(N, 3) for key in ("short_score", "score", "short_eos")]
        assert np.array_equal(tab["method"].to_numpy().reshape(N, 3), np.tile(BASIC, (N, 1)))
        db = tab["cluster"].to_numpy().reshape(N, 3)
        assert (db == db[:, :1]).all()
        report[reader] = budget_contrast(*cols, db[:, 0])
        for group, result in report[reader].items():
            row = dict(reader=reader, replay_at_96=group, n=result["n"], databases=result["databases"])
            for method, counts in result["counts"].items():
                row.update({f"{method}_{key}": v for key, v in counts.items()})
            for k in ("gap96", "gap256", "change"):
                center, lo, hi = result["question"][k]
                _, ldb, hdb = result["database"][k]
                row.update(
                    {
                        k: center,
                        k + "_lo": lo,
                        k + "_hi": hi,
                        k + "_database_lo": ldb,
                        k + "_database_hi": hdb,
                    }
                )
            rows.append(row)
    return report, rows


def execution_counts(scores, valid):
    """Partition the observed SQL gap by executability, with raw in the first column."""
    y, v = np.asarray(scores), np.asarray(valid)
    if y.ndim != 2 or y.shape[1] != 2 or y.shape != v.shape or not len(y):
        raise ValueError("Expected raw and frame results for the same queries")
    if not np.isin(y, (0, 1)).all() or not np.isin(v, (0, 1)).all() or (y > v).any():
        raise ValueError("Every successful query must be executable")
    a, b = v.astype(bool).T
    x, z = y.astype(int).T
    result = {}
    for group, mask in (
        ("both", a & b),
        ("raw_only", a & ~b),
        ("frame_only", ~a & b),
        ("neither", ~a & ~b),
    ):
        result[group] = dict(
            n=int(mask.sum()),
            raw=int(x[mask].sum()),
            frame=int(z[mask].sum()),
            raw_only_correct=int((mask & (x > z)).sum()),
            frame_only_correct=int((mask & (x < z)).sum()),
            net_raw=int((x[mask] - z[mask]).sum()),
        )
    assert sum(v["n"] for v in result.values()) == len(y)
    assert sum(v["net_raw"] for v in result.values()) == int((x - z).sum())
    return result


def sql_execution(s, root=EVIDENCE):
    tag = TASKS.index("sql")
    model = s.models.index("q7")
    main = [
        np.stack([s(k, method)[model, tag] for method in ("raw", "frame")], axis=1)
        for k in ("score", "valid")
    ]
    result = {"main": execution_counts(*main)}
    for reader in ("sql", "sql2"):
        tab = load_table("q7", "long-" + reader, root)
        for limit, prefix in ((96, "short_"), (256, "")):
            result[f"{reader}_{limit}"] = execution_counts(
                *(tab[prefix + k].to_numpy().reshape(N, 3)[:, 1:] for k in ("score", "valid"))
            )
    return result


def base_overlap(base, scores, same_text, databases):
    """Break down a paired execution gap by the base and replay grades at 256 tokens."""
    y, z, same, db = map(np.asarray, (base, scores, same_text, databases))
    if (
        not y.size
        or y.ndim != 1
        or db.shape != y.shape
        or same.shape != z.shape
        or z.shape != (y.size, 3)
    ):
        raise ValueError("Pair the base and all three methods on each question")
    if not all(np.isin(v, (0, 1)).all() for v in (y, z, same)):
        raise ValueError("Use binary grades and text matches")
    if np.any(same.astype(bool) & (z != y[:, None])):
        raise ValueError("Identical answers must have the same execution result")
    y, z = y.astype(int), z.astype(int)
    rows = []
    for b in (1, 0):
        for r in (1, 0):
            mask = (y == b) & (z[:, 0] == r)
            if not mask.any():
                continue
            # Keep the two discordances separate. A net gap can hide many changes.
            raw, frame = z[mask, 1:].T
            gap = raw - frame
            row = dict(
                base=b,
                replay=r,
                n=int(mask.sum()),
                databases=len(np.unique(db[mask])),
                raw=int(raw.sum()),
                frame=int(frame.sum()),
                raw_only=int((gap == 1).sum()),
                frame_only=int((gap == -1).sum()),
                raw_base_text=int(same[mask, 1].sum()),
                frame_base_text=int(same[mask, 2].sum()),
            )
            for unit, labels in (("question", np.arange(len(raw))), ("database", db[mask])):
                draws = weights(np.random.default_rng(SEED), labels) @ gap
                lo, hi = np.quantile(draws, [0.025, 0.975])
                row.update({unit + "_lo": float(lo), unit + "_hi": float(hi)})
            row["raw_minus_frame"] = float(gap.mean())
            rows.append(row)
    assert sum(v["n"] for v in rows) == len(y)
    assert sum(v["raw_only"] - v["frame_only"] for v in rows) == int((z[:, 1] - z[:, 2]).sum())
    return rows


def sql_base(root=EVIDENCE):
    """Prompt-keyed text digests test whether the same decoded string was produced."""
    b = load_table("q7", "long-base", root)
    assert b.num_rows == N and set(b["method"].to_pylist()) == {"native"}
    rows = []
    for reader in ("sql", "sql2"):
        t = load_table("q7", "long-" + reader, root)
        assert np.array_equal(t["method"].to_numpy().reshape(N, 3), np.tile(BASIC, (N, 1)))
        for k in ("sha", "cluster", "uid"):
            assert (t[k].to_numpy().reshape(N, 3) == b[k].to_numpy()[:, None]).all()
        same = t["text_hash"].to_numpy().reshape(N, 3) == b["text_hash"].to_numpy()[:, None]
        by_group = base_overlap(
            b["score"].to_numpy(), t["score"].to_numpy().reshape(N, 3), same, b["cluster"].to_numpy()
        )
        rows.extend(dict(reader=reader, **r) for r in by_group)
    return rows
