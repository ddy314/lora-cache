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
