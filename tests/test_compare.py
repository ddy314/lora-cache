"""Exercise the public compare command with tiny local checkpoints and a real cache."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("pyarrow")
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from examples.compare import run


def test_compare(tmp_path, capsys):
    torch.manual_seed(73)
    base = tmp_path / "base"
    writer, reader = tmp_path / "tool", tmp_path / "qa"
    # Wrapping a tiny Qwen2 in PEFT exercises the same save/load path as the L4 example.
    cfg = Qwen2Config(
        vocab_size=21,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=48,
        max_position_embeddings=256,
        eos_token_id=1,
        bos_token_id=2,
        tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(cfg)
    model.save_pretrained(base)
    words = ["?", "<end>", "<start>", "the", "ticket", "office", "at", "opens", "six", "when"]
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="?"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="?", eos_token="<end>", bos_token="<start>"
    ).save_pretrained(base)
    for dest in [writer, reader]:
        net = peft.get_peft_model(
            Qwen2ForCausalLM.from_pretrained(base),
            peft.LoraConfig(
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                r=2,
                lora_alpha=3,
            ),
        )
        for key, p in net.named_parameters():
            if "lora_B" in key:
                with torch.no_grad():
                    p.normal_(std=0.12)
        net.save_pretrained(dest)
    doc = tmp_path / "notice.txt"
    doc.write_text("the ticket office opens at six")
    samples = tmp_path / "fit.jsonl"
    samples.write_text('{"prefix":"ticket office six","suffix":"when opens"}\n')
    args = SimpleNamespace(
        base=base,
        writer=writer,
        reader=reader,
        document=doc,
        question="when",
        device="cpu",
        steps=4,
        chunk=8,
        blocks=samples,
        ceiling=10,
    )
    out = tmp_path / "exports"
    run(args, out)
    lines = capsys.readouterr().out.splitlines()
    scores = {s.split()[0]: s.split()[1:4] for s in lines[-5:-1]}
    assert set(scores) == {"replay", "raw", "hooks", "compiled"}
    assert scores["replay"] == ["0.0000", "0.000", "yes"]
    assert float(scores["raw"][0]) > 0
    assert scores["hooks"][2] == scores["compiled"][2]
    for a, b in zip(scores["hooks"][:2], scores["compiled"][:2], strict=True):
        assert float(a) == pytest.approx(float(b), abs=0.002)
    assert len(list(out.glob("*/adapter_model.safetensors"))) == 2
    assert "preserved prefix" in lines[-1]
