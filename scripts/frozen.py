"""Validate the exact adapter and frame files for a frozen evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "parameters.json"
MODELS = ("q05", "sm17", "q4", "q7")


def files(model, controls):
    if model not in MODELS:
        raise ValueError(model)
    names = (
        ["tool", "sql", "rag", "call", "sql2"]
        if model == "q7"
        else [model + "-" + k for k in ("tool", "sql", "qa")]
    )
    for name in names:
        if controls:
            for tag in ("matched", "r8"):
                yield f"tmp/frames/{model}-{tag}/{name}.safetensors"
        else:
            yield f"tmp/frames/{model}/{name}.safetensors"
            if model != "q7":
                yield f"tmp/models/{name}/adapter_config.json"
                yield f"tmp/models/{name}/adapter_model.safetensors"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(model, controls, root=ROOT):
    expected = json.loads((root / "configs" / "parameters.json").read_text())
    paths = {}
    for rel in files(model, controls):
        path = root / rel
        if not path.is_file() or digest(path) != expected[rel]:
            archive = "controls" if controls else "adapters"
            raise ValueError(f"Missing or changed {rel}. Extract {archive}.zip in a fresh project.")
        paths[rel] = path
    return paths


def guard(model, root=ROOT):
    """Never mix the frozen artifacts with a partial fit or training run."""
    for path in (root / "tmp/frames" / model, root / "tmp/frames" / f"{model}-matched"):
        if (
            path.is_dir()
            and any(path.glob("*.safetensors"))
            and not (root / "results" / model / "calibration.json").is_file()
        ):
            raise ValueError(
                f"Found exported files under {path}. Use cloud/replay.sh or a fresh fit directory."
            )
    for rel in files(model, False):
        if not rel.startswith("tmp/models/"):
            continue
        path = root / rel
        record = root / "results" / model / "train" / (path.parent.name + ".json")
        if path.exists() and (
            not record.is_file()
            or (
                path.suffix == ".safetensors"
                and digest(path) != json.loads(record.read_text())["sha256"]
            )
        ):
            raise ValueError(
                f"Unmatched trained adapter {path}. Use cloud/replay.sh or a fresh fit directory."
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=MODELS)
    p.add_argument("--before-fit", action="store_true")
    a = p.parse_args()
    if a.before_fit:
        guard(a.model)
    else:
        paths = {**verify(a.model, False), **verify(a.model, True)}
        print(f"{a.model} verified {len(paths)} frozen parameter files", flush=True)
