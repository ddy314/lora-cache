"""Check archive vs chain semantics with two padded dialogues and a reversible control."""

from itertools import permutations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from scripts.dialogue import measure as live
from scripts.rewrite import distortion, measure, translate
from src.dialogues import Dialogue
from src.ragged import Ragged
from tests.test_network import coordinates, toy


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@torch.inference_mode()
def test_chaining_a_shared_frame_is_path_independent(family):
    d = toy(family)
    bank = {k: coordinates() for k in "abc"}
    rows = [
        Dialogue(
            "alpha", [[1, 2, 3, 4], [5, 6], [7, 8, 9], [10, 11], [12, 13, 14]], [1, 2, 1, 2], 1, "one"
        ),
        Dialogue(
            "beta", [[4, 7, 8], [3, 1, 5], [7, 9], [4, 5, 8], [6, 7, 2, 3]], [2, 1, 2, 2], 1, "two"
        ),
    ]
    for initial in (0, 2):
        res = live(d, list("abc"), bank, rows, 4, [initial], True)[0]
        maps = {}
        for a, b in permutations("abc", 2):
            relative = bank[b].rebase(bank[a])
            for m in ("F", "8"):
                maps[a, b, m] = relative.mat, relative.bias
            maps[a, b, "D"] = torch.eye(8).expand_as(relative.mat), torch.full_like(relative.bias, 0.02)
        out = measure(d, rows, dict(roles=list("abc"), owner="abc"[initial], rows=res), maps)
        for ref, z in zip(res, out, strict=True):
            for step, rec in zip(ref["turns"], z["turns"], strict=True):
                for key in ("chain8", "archive8", "chainF"):
                    np.testing.assert_allclose(rec["metrics"][key], step["metrics"]["frame"], atol=2e-6)
                if rec["drift"]:
                    errs = rec["drift"]
                    assert errs["chainF"] < 1.0e-10 and errs["chain8"] < 1.0e-10
                    assert errs["archiveD"] == 0 and errs["chainD"] > 0.0001


@torch.inference_mode()
def test_rewrite_mask_does_not_score_leftover_padding():
    d = toy()
    ref, buf = [Ragged(d, 2, 12) for _ in range(2)]
    ids = [[1], [2, 3, 4]]
    for s in (ref, buf):
        s.append(ids, "a")
    buf.kv[:, 1, 0, :, 1:3] = 5000
    assert distortion(ref, buf, 3) == [0.0, 0.0]
    k = buf.kv[:, 0].clone()
    transform = coordinates()
    translate(buf.kv, (transform.mat, transform.bias), 1, 3)
    assert torch.equal(buf.kv[:, 0], k)
    a, b = distortion(ref, buf, 3)
    assert a == 0 and b > 0
