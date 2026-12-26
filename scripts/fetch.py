"""Download only immutable public assets and verify each file before use."""

import hashlib
import json
import subprocess
import time
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "configs/assets.json").read_text())


def digest(p, meta):
    if "sha256" in meta:
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    return (
        hashlib.sha1(f"blob {meta['size']}\0".encode() + p.read_bytes()).hexdigest() == meta["git_blob"]
    )


def get(task):
    key, rel, meta = task
    spec = ASSETS[key]
    d = "data" if spec["repo"].startswith("datasets/") else "models"
    path = ROOT / "tmp" / d / key / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == meta["size"] and digest(path, meta):
        return
    if path.parent.is_symlink():
        raise RuntimeError(f"Unverified linked asset {path}")
    url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{rel}"
    tmp = path.with_suffix(path.suffix + ".part")
    for i in range(6):
        rc = subprocess.call(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "12",
                "--speed-time",
                "45",
                "--speed-limit",
                "2048",
                "--max-time",
                "1000",
                "-o",
                str(tmp),
                f"{url}?download=true&retry={i}",
            ]
        )
        if rc == 0 and tmp.stat().st_size == meta["size"] and digest(tmp, meta):
            tmp.replace(path)
            print("verified", key, rel, meta["size"], flush=True)
            return
        time.sleep(1 + i)
    raise RuntimeError(url)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("assets", nargs="+", choices=ASSETS)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--tokenizers-only",
        action="store_true",
        help="Only fetch tokenizer.json for each named backbone",
    )
    a = p.parse_args()
    if a.tokenizers_only and any("tokenizer.json" not in ASSETS[k]["files"] for k in a.assets):
        p.error("Choose only backbones for --tokenizers-only")
    files = [
        (k, n, f)
        for k in a.assets
        for n, f in ASSETS[k]["files"].items()
        if not a.tokenizers_only or n == "tokenizer.json"
    ]
    with ThreadPoolExecutor(a.workers) as pool:
        list(pool.map(get, files))
