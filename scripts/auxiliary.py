"""Export matched controls for evaluation on a second device."""

from argparse import ArgumentParser
from pathlib import Path

from src.tasks import experts
from src.values import OPTIONS, estimate

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("model")
    a = p.parse_args()
    for tag in ["r8", "matched"]:
        for name in experts(a.model):
            out = Path("tmp/frames") / (a.model + "-" + tag) / (name + ".safetensors")
            estimate(a.model, name, **OPTIONS[tag]).save(out)
            print(tag, name, flush=True)
