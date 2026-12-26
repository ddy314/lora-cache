import numpy as np
import pytest

from analysis.outcomes import base_overlap, budget_contrast, execution_counts, transitions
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


def test_sql_scores_share_their_earlier_tokens():
    x = np.array([[1, 1, 0], [0, 0, 0], [0, 1, 1], [0, 0, 1]])
    y = np.array([[1, 1, 1], [1, 0, 1], [0, 0, 0], [0, 1, 1]])
    stop = np.array([[1, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]])
    db = ["db1", "db1", "db2", "db3"]
    result = budget_contrast(x, y, stop, db)
    all_rows = result["all"]
    assert all_rows["databases"] == 3
    assert all_rows["counts"]["frame"] == dict(short=2, full=3, gained=2, lost=1)
    assert all_rows["counts"]["raw"] == dict(short=2, full=2, gained=1, lost=1)
    for unit in ("question", "database"):
        assert all_rows[unit]["change"][0] == 0.25
        assert result["ended"][unit]["change"][0] == 0.5
        assert result["capped"][unit]["change"][0] == 0.0
        assert result["capped"][unit]["gap256"][0] == 0.5
    fixed = budget_contrast(x, x, np.ones_like(x), db)
    assert set(fixed) == {"all", "ended"}
    assert fixed["ended"]["database"]["change"] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="already at EOS"):
        budget_contrast(x, y, np.ones_like(x), db)
    with pytest.raises(ValueError, match="binary"):
        budget_contrast(x / 2, y, stop, db)
    with pytest.raises(ValueError, match="per question"):
        budget_contrast(x, y, stop, db[:-1])


def test_partition_execution_gap():
    data = [[1, 0], [0, 1], [1, 0], [0, 0], [1, 0], [0, 0]]
    masks = [[1, 1], [1, 1], [1, 0], [0, 1], [1, 1], [0, 0]]
    out = execution_counts(data, masks)
    assert out["both"] == dict(n=3, raw=2, frame=1, raw_only_correct=2, frame_only_correct=1, net_raw=1)
    assert out["raw_only"]["net_raw"] == 1
    assert out["frame_only"]["net_raw"] == 0 and out["neither"]["n"] == 1
    with pytest.raises(ValueError, match="executable"):
        execution_counts(data, np.zeros_like(masks))
    with pytest.raises(ValueError, match="same queries"):
        execution_counts(data, masks[1:])


def test_base_success_and_decoded_identity_are_separate():
    base = np.array([1, 1, 1, 0, 0])
    scores = np.array([[0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 1, 0], [0, 0, 0]])
    same = np.zeros_like(scores)
    same[0, 1] = same[3, 2] = 1
    db = ["a", "a", "b", "b", "c"]
    out = {(r["base"], r["replay"]): r for r in base_overlap(base, scores, same, db)}
    assert set(out) == {(1, 0), (0, 1), (0, 0)}
    r = out[1, 0]
    assert r["n"] == 3 and r["databases"] == 2
    assert r["raw"] == r["frame"] == 2 and r["raw_minus_frame"] == 0
    assert r["raw_only"] == r["frame_only"] == 1
    assert r["raw_base_text"] == 1 and r["frame_base_text"] == 0
    assert r["question_lo"] < 0 < r["question_hi"]
    assert out[0, 1]["frame_base_text"] == 1
    assert out[0, 1]["database_lo"] == out[0, 1]["database_hi"] == 1
    with pytest.raises(ValueError, match="Pair"):
        base_overlap(base, scores[::-1, 1:], same, db)
    with pytest.raises(ValueError, match="binary"):
        base_overlap(base * 2, scores, same, db)
    same[0, 0] = 1
    with pytest.raises(ValueError, match="Identical"):
        base_overlap(base, scores, same, db)
