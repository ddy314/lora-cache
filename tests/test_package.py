"""The two source releases are portable, independent of file metadata and self-checking."""

import hashlib
import os
import zipfile

import pytest

from scripts import package


@pytest.mark.parametrize("name", ["", "a/../b", "/outside", "./here", "file\\path", "bad\nfile", "a:b"])
def test_archive_names(name):
    assert not package.safe(name)


def test_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(package, "ROOT", tmp_path)
    monkeypatch.setattr(package, "OUT", tmp_path)
    item = tmp_path / "run.sh"
    item.write_bytes(b"hi\n")
    listing = {"cloud/run.sh": item, "some/data.txt": b"42\n"}
    first = package.bundle("test", listing, prefix="project/")
    os.utime(item, (1, 1))
    second = package.bundle("test", dict(reversed(list(listing.items()))), prefix="project/")
    assert first == second
    with zipfile.ZipFile(tmp_path / "test.zip") as z:
        expected = []
        for entry in sorted(listing):
            content = z.read("project/" + entry)
            expected.append(f"{hashlib.sha256(content).hexdigest()}  {entry}\n")
        assert z.read("project/SHA256SUMS").decode() == "".join(expected)
        assert z.getinfo("project/cloud/run.sh").external_attr >> 16 == 0o100755
        assert z.getinfo("project/some/data.txt").external_attr >> 16 == 0o100644
    link = tmp_path / "link"
    link.symlink_to(item)
    with pytest.raises(ValueError):
        package.payload(link)
    with pytest.raises(ValueError):
        package.bundle("test", {"SHA256SUMS": b"test"})
    assert package.sha((tmp_path / "test.zip").read_bytes()) == first


def test_tutorial_starts_without_a_model_or_secrets():
    import ast
    import json

    name = "examples/handoff.ipynb"
    assert name in package.TOP
    tutorial = json.loads((package.ROOT / name).read_text(encoding="utf8"))
    cells = {block["id"]: block for block in tutorial["cells"]}
    assert len(cells) == len(tutorial["cells"])
    assert 'mode = "records"' in cells["mode"]["source"][0]
    for block in cells.values():
        if block["cell_type"] != "code":
            continue
        ast.parse("".join(block["source"]))
        for output in block["outputs"]:
            if output["output_type"] == "display_data":
                assert block["id"] == "chart" and "image/png" in output["data"]
            else:
                assert output["output_type"] == "stream" and output["name"] == "stdout"
                assert block["id"] in ("read-records", "compute", "sample", "verify")
    assert not cells["models"]["outputs"]
