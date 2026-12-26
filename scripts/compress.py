"""Fit all rank ceilings from the original per-adapter calibration moments."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.records import emit
from src.tasks import experts
from value_frames import RankMenu, Values
from value_frames.budget import directions

CAPS = (32, 64, 128)
VARIANTS = [k + str(c) for c in CAPS for k in ("even", "select")]


def digest(frame):
    return hashlib.sha256(frame.mat.numpy().tobytes() + frame.bias.numpy().tobytes()).hexdigest()


@torch.inference_mode()
def collect(model):
    rank = 8 if model == "q05" else 16
    groups = 7
    report = dict(backbone=model, rank=rank, groups=groups, ceilings=CAPS, experts={})
    for name in experts(model):
        pack = load_file(f"tmp/read/{model}/both_{name}.safetensors")
        chat = load_file(f"tmp/chat/{model}/chat_{name}.safetensors")
        menu = RankMenu({k: (pack[k] + chat[k]) * 0.5 for k in pack})
        original = Values.load(Path("tmp/frames") / model / (name + ".safetensors"))
        reference = menu.choose(8 * menu.heads, balanced=True)
        for k in ("mat", "bias"):
            torch.testing.assert_close(
                getattr(reference.values, k), getattr(original, k), atol=2e-6, rtol=0
            )
        obj = report["experts"][name] = dict(
            menu=menu.gains.tolist(), reference=digest(original), cases={}
        )
        for ceiling in CAPS:
            budget = directions(ceiling, rank, rank, groups)
            even = menu.choose(budget, balanced=True)
            plan = menu.choose(budget)
            assert torch.all(plan.gains.sum(-1) >= even.gains.sum(-1) - 1e-10)
            for phase, choice in [("even", even), ("select", plan)]:
                label = phase + str(ceiling)
                ranks = choice.ranks
                f = choice.values
                output = Path("tmp/frames") / (model + "-" + label) / (name + ".safetensors")
                f.save(output)
                rank_v = rank + ranks.sum(-1)
                rank_o = rank + groups * ranks.sum(-1)
                assert max(rank_v.max(), rank_o.max()) <= ceiling
                obj["cases"][label] = dict(
                    ceiling=ceiling,
                    directions=budget,
                    ranks=ranks.tolist(),
                    gain=choice.gains.sum().item(),
                    v=rank_v.tolist(),
                    o=rank_o.tolist(),
                    digest=digest(f),
                )
        print(
            name,
            "head rank menu",
            list(menu.gains.shape),
            {k: round(v["gain"], 4) for k, v in obj["cases"].items()},
            flush=True,
        )
    emit(Path(model) / "compression.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q05", "q7"])
    collect(p.parse_args().model)
