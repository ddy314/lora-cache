"""Create deterministic, allow-listed archives and verify their contents on readback."""

import argparse
import gzip
import hashlib
import json
import os
import struct
import zipfile
from pathlib import Path, PurePosixPath

from scripts.frozen import MODELS, verify
from src.records import publish

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts"
PROJECT = "lora-cache"
TOP = (
    "README.md",
    "README.zh-CN.md",
    "CITATION.cff",
    "examples/handoff.ipynb",
    "Makefile",
    "requirements.txt",
    "requirements-models.txt",
    "pyproject.toml",
    ".gitignore",
)
FORMATS = {
    "analysis": (".py", ".html"),
    "cloud": (".sh",),
    "configs": (".json",),
    "docs": (".md",),
    "evidence": (".parquet", ".gz"),
    "replications": (".parquet", ".gz"),
    "examples": (".py", ".jsonl", ".sh"),
    "reports": (".csv", ".json"),
    "scripts": (".py",),
    "src": (".py",),
    "tests": (".py",),
    "value_frames": (".py",),
    "artifacts/figures": (".json", ".png", ".svg", ".pdf"),
}
PAPERS = ("one-kv-cache.pdf", "iclr-preview.pdf")


def text(file):
    return json.loads(file.read_text())


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def payload(item):
    if isinstance(item, bytes):
        return item
    if not item.is_file() or item.is_symlink() or not item.resolve().is_relative_to(ROOT):
        raise ValueError(f"Missing or unsafe file {item}")
    return item.read_bytes()


def safe(name):
    return (
        name
        and not PurePosixPath(name).is_absolute()
        and name == str(PurePosixPath(name))
        and not set(name.split("/")) & {"", ".", ".."}
        and not any(k in name for k in "\\\n\r:")
    )


def bundle(name, entries, *, prefix="", manifest="SHA256SUMS"):
    if not entries or manifest in entries:
        raise ValueError("Empty archive or reserved manifest name")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (name + ".zip")
    temp = path.with_name(path.name + ".tmp")
    digests = {}

    def add(z, key, b):
        key = prefix + key
        if not safe(key):
            raise ValueError(key)
        it = zipfile.ZipInfo(key, (2026, 12, 26, 0, 0, 0))
        it.create_system = 3
        it.external_attr = (0o100755 if key.endswith(".sh") else 0o100644) << 16
        z.writestr(it, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

    with zipfile.ZipFile(temp, "w") as z:
        for key, item in sorted(entries.items()):
            b = payload(item)
            digests[key] = sha(b)
            add(z, key, b)
        listing = "".join(f"{v}  {k}\n" for k, v in digests.items()).encode()
        add(z, manifest, listing)
    with zipfile.ZipFile(temp) as z:
        if len(z.infolist()) != len(entries) + 1 or z.read(prefix + manifest) != listing:
            raise ValueError("Invalid file listing")
        for key, d in digests.items():
            if sha(z.read(prefix + key)) != d:
                raise ValueError(key)
    os.replace(temp, path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(
        f"{path.name}  {len(entries)} files  {path.stat().st_size / 2**20:.1f} MiB  {digest}", flush=True
    )
    return digest


def sources():
    p = ROOT / "paper"
    out = {}
    for pattern in ("*.tex", "*.bib", "iclr/*.sty", "iclr/*.bst", "figures/*.pdf", "tables/*.tex"):
        for f in p.glob(pattern):
            out[f.relative_to(p).as_posix()] = f
    for key in (
        "body.tex",
        "paper.tex",
        "iclr-preview.tex",
        "references.bib",
        "figures/overview.pdf",
        "tables/numbers.tex",
    ):
        if key not in out:
            raise FileNotFoundError(key)
    return out


def article():
    info = """One KV Cache for Many LoRA Experts
Daoyu Dong

Build the two-column preprint from this directory with a full TeX Live installation.

    latexmk -pdf -halt-on-error paper.tex

For the separate author preview under the ICLR 2027 style, use

    TEXINPUTS=./iclr: latexmk -pdf -halt-on-error iclr-preview.tex

The two versions use the same article body. The preview carries no publication or
submission status. For PDFLaTeX without BibTeX, prebuilt bibliographies are included.
The two ICLR style files retain their original notices. All data tables are already
typeset and all figures are vector PDFs.
"""
    out = sources()
    for stem in ("paper", "iclr-preview"):
        out[stem + ".bbl"] = ROOT / "paper/.build" / (stem + ".bbl")
    out["README.txt"] = info.encode()
    return out


def project():
    out = {k: ROOT / k for k in TOP}
    for folder, endings in FORMATS.items():
        for f in (ROOT / folder).rglob("*"):
            if (
                f.is_file()
                and f.suffix in endings
                and not any(p.startswith(".") or p == "__pycache__" for p in f.relative_to(ROOT).parts)
            ):
                out[f.relative_to(ROOT).as_posix()] = f
    out.update({"paper/" + k: v for k, v in sources().items()})
    for key in [
        "evidence/SHA256SUMS",
        "replications/retrained/SHA256SUMS",
        "replications/frozen/SHA256SUMS",
        *[f"replications/seed-{seed}/SHA256SUMS" for seed in (2203, 3203, 4203)],
        "reports/training-seeds.json",
        "reports/replications.json",
        "reports/estimates.json",
        "reports/outcomes.csv",
        "reports/sql-budget.csv",
        "reports/sql-base.csv",
        "artifacts/explorer.html",
    ] + ["artifacts/" + p for p in PAPERS]:
        out[key] = ROOT / key
    for m in MODELS:
        for n in ("main.parquet", "studies.json.gz"):
            if f"evidence/{m}/{n}" not in out:
                raise ValueError("The compact evidence is incomplete")
    return out


def verify_frame(f, record):
    b = payload(f)
    header = struct.unpack("<Q", b[:8])[0]
    meta = json.loads(b[8 : 8 + header])
    raw = b[8 + header :]
    if (
        set(meta) != {"mat", "bias"}
        or len(b) != record["bytes"]
        or meta["mat"]["shape"] != record["shape"]
    ):
        raise ValueError(f)
    chunks = []
    for k in ("mat", "bias"):
        lo, hi = meta[k]["data_offsets"]
        if meta[k]["dtype"] != "F32" or not 0 <= lo < hi <= len(raw):
            raise ValueError(f)
        chunks.append(raw[lo:hi])
    if sha(b"".join(chunks)) != record["digest"]:
        raise ValueError(f)


def state(m):
    path = ROOT / "evidence" / m / "studies.json.gz"
    if path.exists():
        with gzip.open(path) as f:
            obj = json.load(f)
        if "frames" in obj:
            return obj
    path = ROOT / "results" / m
    return dict(
        frames=text(path / "frames.json"),
        train={f.stem: text(f) for f in (path / "train").glob("*.json")},
    )


def parameters(models):
    """Only our adapters and our value maps. All upstream checkpoints remain external."""
    out = {}
    banks = {}
    for m in models:
        verify(m, False)
        bank = state(m)
        expected = (
            ["tool", "sql", "rag", "call", "sql2"]
            if m == "q7"
            else [m + "-" + k for k in ["tool", "sql", "qa"]]
        )
        banks[m] = expected
        if {a["name"] for a in bank["frames"]} != set(expected):
            raise ValueError(m)
        for item in bank["frames"]:
            name = item["name"]
            rel = f"tmp/frames/{m}/{name}.safetensors"
            verify_frame(ROOT / rel, item)
            out[rel] = ROOT / rel
            if m != "q7":
                for file in ("adapter_config.json", "adapter_model.safetensors"):
                    rel = f"tmp/models/{name}/{file}"
                    out[rel] = ROOT / rel
                if sha(payload(out[rel])) != bank["train"][name]["sha256"]:
                    raise ValueError(name)
    name = "q05-demo" if len(models) == 1 else "adapters"
    note = """Unpack at the lora-cache project root. This package supplies the original learned
value maps and the locally trained LoRA adapters for the listed banks. It contains
no backbone, public 7B adapter, training text, or evaluation prompt.

Install the model environment and set PYTHONPATH to the project root. For a short
two-switch example, run python scripts/fetch.py q05 and then python examples/peft_handoff.py.
For another bank fetch the corresponding backbone with scripts/fetch.py first.
The 7B bank additionally requires the five source adapters named in configs/assets.json.
The frame files are keyed to those exact revisions. To reproduce fitted comparison
methods or the paired studies, follow docs/reproduction.md for calibration and data.
Upstream models and datasets retain their own terms.
"""
    out[f"tmp/{name}.txt"] = (note + "\n" + json.dumps(banks, indent=2) + "\n").encode()
    return out


def peft_example():
    """A standalone example for users who only need the exported adapters."""
    info = state("q05")["compiled64"]
    if info["sites"] != 64 or info["comparison"]["flip"] != 0 or not info["prefix_unchanged"]:
        raise ValueError("Expected the verified compact 0.5B export")
    items = {
        x: ROOT / x for x in ["examples/compiled_handoff.py", "scripts/fetch.py", "configs/assets.json"]
    }
    for name, stat in info["experts"].items():
        base = Path("tmp/compiled/q05-select64") / name
        conf = text(ROOT / base / "adapter_config.json")
        if (
            set(conf["rank_pattern"].values()) | {conf["r"]} != set(stat["ranks"])
            or not conf["lora_bias"]
        ):
            raise ValueError(name)
        if (ROOT / base / "adapter_model.safetensors").stat().st_size != stat["bytes"]:
            raise ValueError(name)
        for file in ("adapter_model.safetensors", "adapter_config.json"):
            items[(base / file).as_posix()] = ROOT / base / file
    items["requirements.txt"] = b"""torch>=2.14.0,<2.15
transformers==4.57.6
peft==0.18.1
accelerate==1.14.0
safetensors==0.8.0
"""
    items["README.txt"] = b"""One KV Cache for Many LoRA Experts
Standalone PEFT example for Qwen2.5-0.5B-Instruct

This folder contains three locally trained adapters. Each incorporates a
learned affine value map. All exported ranks are at most 64. The writer
uses the tool adapter, then the reading adapter answers the question.
The base model is fetched from its original repository at a pinned revision.

Install a suitable PyTorch build, then run from this folder with Python 3.12.

    python -m pip install -r requirements.txt
    python scripts/fetch.py q05
    python examples/compiled_handoff.py --verify

Use --device cpu for FP32 or --device cuda for bfloat16. To supply a document,
pass --document notes.txt --question "Where does the conference take place?"
Only the optional --verify check makes a CPU copy of the prefix to check
that its addresses and contents remain unchanged. These adapters use PEFT
lora_bias. Keep them unmerged. A warning about merging into a bias-free
layer is expected. Do not apply any additional value transforms.

Check the files with sha256sum -c SHA256SUMS on Linux. The demonstration
uses one process and one active request. It does not require value_frames.
"""
    return items


def main():
    choices = ("paper-source", "one-kv-cache", "q05-demo", "adapters", "controls", "q05-peft")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=choices, nargs="+", default=choices[:2])
    a = p.parse_args()
    for name in a.only:
        if name == "paper-source":
            bundle(name, article())
        elif name == "one-kv-cache":
            bundle(name, project(), prefix=PROJECT + "/")
            with zipfile.ZipFile(OUT / (name + ".zip")) as z:
                # Match the release exactly, excluding the manifest itself.
                publish(ROOT / "SHA256SUMS", z.read(PROJECT + "/SHA256SUMS"))
        elif name == "q05-peft":
            bundle(name, peft_example(), prefix="q05-peft/")
        elif name == "controls":
            controls = {k: v for m in MODELS for k, v in verify(m, True).items()}
            bundle(name, controls, manifest="tmp/controls.sha256")
        else:
            bundle(
                name,
                parameters(MODELS[:1] if name == "q05-demo" else MODELS),
                manifest=f"tmp/{name}.sha256",
            )


if __name__ == "__main__":
    main()
