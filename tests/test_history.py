"""Compare both crossed trajectories with separate, explicit materializations."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from scripts.dialogue import capacity, compare, probes, seed_with
from scripts.dialogue import measure as live
from scripts.history import FIELDS, Capture, measure, references
from src.dialogues import Dialogue
from src.ragged import Ragged
from tests.test_network import coordinates, toy
from value_frames import Values


def conversations():
    return [
        Dialogue(
            "alpha", [[1, 2, 3, 4], [5, 6], [7, 8, 9], [10, 11], [12, 13, 14]], [1, 2, 1, 2], 1, "one"
        ),
        Dialogue(
            "beta", [[4, 7, 8], [3, 1, 5], [7, 9], [4, 5, 8], [6, 7, 2, 3]], [2, 1, 2, 2], 1, "two"
        ),
    ]


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("identity", [True, False])
@torch.inference_mode()
def test_fork_and_discard(family, identity):
    d = toy(family)
    bank = {k: Values.identity(3, 2, 8) if identity else coordinates() for k in "abc"}
    roles, rows = list("abc"), conversations()
    ref = references(d, rows, roles)
    for start in (0, 2):
        owner = roles[start]
        original = live(d, roles, bank, rows, 4, [start])[0]
        result = measure(d, rows, dict(owner=owner, roles=roles, rows=original), bank, ref)
        for k in ("FR", "RF"):
            taps = {name: Capture(bank[name]) for name in roles}
            trajectory = Ragged(d, 2, capacity(rows), taps if k[1] == "F" else None)
            blocks = []
            for j in range(4):
                name = roles[j % 3] if j else owner
                left = trajectory.span
                trajectory.append([x.blocks[j] for x in rows], name)
                blocks.append((name, left, trajectory.span, list(taps[name].native)))
                taps[name].native.clear()
                # Recreate the view from the whole saved history for a single read.
                tmp = Ragged(d, 2, capacity(rows), bank if k[0] == "F" else None)
                seed_with(tmp, trajectory)
                for producer, a, b, native in blocks:
                    for i in range(d.n):
                        dst = tmp.kv[i, 1, :, :, a:b]
                        if k[1] == "F":
                            dst.copy_(native[i])
                        else:
                            dst.copy_(bank[producer].encode(i, None, None, dst)[2])
                y = tmp.append([x.blocks[j + 1] for x in rows], roles[(j + 1) % 3])
                scores = compare(d, ref[j + 1], probes(d, y, rows, j), [x.probes[j] for x in rows])
                for score, r in zip(scores, result["rows"], strict=True):
                    vals = r["turns"][j]
                    assert score == vals[k]
                    if identity:
                        assert all(score == vals[x] for x in FIELDS)
