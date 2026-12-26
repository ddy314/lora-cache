"""Frozen runs cannot silently replace trained weights or miss a comparison."""

import hashlib
import json

import pytest

from scripts.frozen import MANIFEST, MODELS, files, guard, verify
from scripts.package import safe


def test_inventory():
    expected = json.loads(MANIFEST.read_text())
    keys = [k for m in MODELS for c in (False, True) for k in files(m, c)]
    assert set(keys) == set(expected) and len(keys) == 60
    assert all(safe(k) and len(bytes.fromhex(expected[k])) == 32 for k in keys)
    assert not any(k.startswith("tmp/models/") for k in files("q7", False))


def test_unrelated_weights(tmp_path):
    guard("q05", tmp_path)
    path = tmp_path / "tmp/models/q05-sql/adapter_model.safetensors"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"weights")
    with pytest.raises(ValueError, match="Unmatched"):
        guard("q05", tmp_path)
    record = tmp_path / "results/q05/train/q05-sql.json"
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(sha256=hashlib.sha256(b"weights").hexdigest())))
    guard("q05", tmp_path)
    path.write_bytes(b"new weights")
    with pytest.raises(ValueError, match="Unmatched"):
        guard("q05", tmp_path)


def test_uncalibrated_maps(tmp_path):
    path = tmp_path / "tmp/frames/q7/rag.safetensors"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="exported"):
        guard("q7", tmp_path)


def test_verify_controls(tmp_path):
    names = list(files("q05", True))
    for k in names:
        f = tmp_path / k
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(k)
    expected = {k: hashlib.sha256(k.encode()).hexdigest() for k in names}
    path = tmp_path / "configs/parameters.json"
    path.parent.mkdir()
    path.write_text(json.dumps(expected))
    assert set(verify("q05", True, tmp_path)) == set(names)
    (tmp_path / names[0]).write_text("changed")
    with pytest.raises(ValueError, match="controls.zip"):
        verify("q05", True, tmp_path)


@pytest.mark.parametrize(
    "key", ["", "../test", "pack/../file", "/tmp", "..", "s\\evil", "C:/test", "a//b"]
)
def test_reject_paths(key):
    assert not safe(key)
