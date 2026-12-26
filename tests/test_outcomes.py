import numpy as np
import pytest

from analysis.outcomes import transitions
from analysis.records import BASIC


def test_breakdowns_preserve_net_grades():
    scores = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1]])
    eos = np.array([[1, 0, 1], [1, 1, 1], [0, 1, 1], [0, 1, 1], [1, 1, 1]])
    a, b, c = transitions(scores, eos, BASIC)
    assert a["changed"] == 0 and a["replay_pass"] == 2
    for row in (b, c):
        assert row["method_pass"] == 3 and row["lost"] == 1 and row["repaired"] == 2
        assert row["changed"] == 3
    assert b["lost_after_replay_eos"] == 1 and c["lost_after_replay_eos"] == 0
    assert b["repaired_after_replay_eos"] == 2 and c["repaired_after_replay_eos"] == 1


def test_rejects_fractional_task_scores_and_incomplete_matrices():
    y = [[1, 1, 0.3]]
    with pytest.raises(ValueError):
        transitions(y, [[1, 1, 1]], BASIC)
    with pytest.raises(ValueError):
        transitions([[1, 1, 0]], [[1, 1]], BASIC)


def test_condition_on_reference_then_resample(monkeypatch):
    from analysis import outcomes
    from analysis.records import METHODS, N

    class Synthetic:
        clusters = np.zeros((3, N))

        def __call__(self, k):
            # For every task the first model always passes and the second fails.
            base = np.zeros((2, 3, N, len(METHODS)))
            base[0] = 1
            base[0, :, : N // 2, METHODS.index("raw")] = 0
            base[1, :, : N // 4, METHODS.index("frame")] = 1
            if k not in ("score", "em"):
                raise ValueError(k)
            return base

    def balanced(rng, idx):
        return np.full((3, len(idx)), 1 / len(idx))

    monkeypatch.setattr(outcomes, "weights", balanced)
    z = outcomes.conditional(Synthetic())
    assert z["lost"]["n"] == 3 * N and z["repaired"]["n"] == 3 * N
    assert z["lost"]["raw_minus_frame"] == [0.5] * 3
    assert z["repaired"]["raw_minus_frame"] == [-0.25] * 3
    assert z["lost"]["counts"]["raw"] == 3 * N // 2
    assert z["repaired"]["counts"]["frame"] == 3 * N // 4
