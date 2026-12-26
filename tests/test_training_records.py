"""An actual optimizer update for multiple adapters must leave distinct, usable records."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
from peft import PeftModel

from scripts import train
from scripts.frozen import digest, guard
from tests.test_network import tiny


def test_training_outputs_are_keyed_by_expert(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DRIVE_DIR", raising=False)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(train.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: tiny())
    monkeypatch.setattr(train, "prepare", lambda tok, task, *a: [(task, [3, 4], [5, 6])])
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/assets.json").write_text(json.dumps({"q05": {"repo": "local"}}))
    folder = tmp_path / "results/q05/train"
    for task in ("qa", "tool", "sql"):
        args = SimpleNamespace(
            name=None,
            model="q05",
            seed=2203,
            steps=1,
            batch=1,
            task=task,
            limit=32,
            checkpoint=False,
            all_linear=False,
            rank=2,
            lr=0.002,
            max_tokens=8,
        )
        train.run(args, device="cpu")
        with pytest.raises(FileExistsError):
            train.run(args, device="cpu")
        guard("q05", tmp_path)
    assert sorted(f.stem for f in folder.glob("*.json")) == ["q05-qa", "q05-sql", "q05-tool"]
    for f in folder.glob("*.json"):
        obj = json.loads(f.read_text())
        assert f.stem == "q05-" + obj["args"]["task"]
        path = tmp_path / "tmp/models" / f.stem
        assert obj["sha256"] == digest(path / "adapter_model.safetensors")
        assert obj["examples"] == [obj["args"]["task"]] and obj["tokens"] == [2]
        model = PeftModel.from_pretrained(tiny(), str(path), local_files_only=True)
        assert torch.isfinite(model(torch.tensor([[3, 4]])).logits).all()
