"""Atomic, durable publication of finished records."""

import hashlib
import json
import os
from pathlib import Path


def publish(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name("." + path.name + f".{os.getpid()}.partial")
    stage.write_bytes(payload)
    os.replace(stage, path)
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(payload).digest():
        raise IOError(f"write verification failed for {path}")


def emit(rel, data):
    payload = (
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    ).encode()
    publish(Path("results") / rel, payload)
    if os.environ.get("DRIVE_DIR"):
        publish(Path(os.environ["DRIVE_DIR"]) / "results" / rel, payload)
