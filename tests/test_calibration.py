"""Standard PEFT calibration matches independently reconstructed grouped-query reads."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from src.decoder import rotate
from tests.test_network import tiny
from value_frames import Block, Session, Values, calibrate
from value_frames.core import fit
from value_frames.observations import add_moments, normalise, rows


def model_pair(family):
    model = tiny(family)
    config = peft.LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["v_proj", "o_proj", "q_proj", "k_proj"],
        init_lora_weights=False,
        task_type="CAUSAL_LM",
    )
    m = peft.get_peft_model(model, config, adapter_name="first")
    m.add_adapter("second", config)
    return m.eval()


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_calibration_matches_replayed_queries(family, tmp_path):
    model = model_pair(family)
    old_grad = [p.requires_grad for p in model.parameters()]
    blocks = [Block(torch.randint(0, 90, (2, 14)), 7, 2), Block(torch.randint(0, 90, (1, 19)), 11)]
    result = calibrate(model, "second", blocks, rank=4)
    assert model.active_adapter == "first"
    assert [p.requires_grad for p in model.parameters()] == old_grad
    assert not model.training
    result.save(tmp_path / "frame.safetensors")
    loaded = Values.load(tmp_path / "frame.safetensors")
    torch.testing.assert_close(loaded.mat, result.mat)
    delta = loaded.mat - torch.eye(8)
    s = torch.linalg.svdvals(delta)
    assert s.max() <= 0.650001 and s[..., 4:].max() < 1e-6
    assert s.sum() > 0.01
    body = model.get_base_model().model

    def forward(ids, pos):
        result = body(ids, output_hidden_states=True, use_cache=True)
        cos, sin = body.rotary_emb(body.embed_tokens.weight, torch.arange(ids.shape[1])[None, :])
        q = []
        for i, h in enumerate(result.hidden_states[:-1]):
            layer = body.layers[i]
            att = layer.self_attn
            z = att.q_proj(layer.input_layernorm(h)).reshape(*ids.shape, 4, 8)
            if hasattr(att, "q_norm"):
                z = att.q_norm(z)
            val = rotate(z.transpose(1, 2), cos[:, None], sin[:, None])
            q.append(val.index_select(2, pos))
        kv = torch.stack([torch.stack([l.keys, l.values]) for l in result.past_key_values.layers])
        return q, kv

    stats = {}
    with torch.inference_mode():
        model.set_adapter("second")
        for block in blocks:
            ids, pos, cut = block.select("cpu")
            q1, k1 = forward(ids, pos)
            with model.disable_adapter():
                q0, k0 = forward(ids, pos)
            for i in range(3):
                add_moments(stats, i, *rows(q1[i], k1[i], k0[i], pos, cut, False))
                add_moments(stats, i, *rows(q0[i], k0[i], k1[i], pos, cut, True))
        m, b, _ = fit(normalise(stats, 3), 4)
        torch.testing.assert_close(result.mat, m)
        torch.testing.assert_close(result.bias, b)
        model.set_adapter("first")
    assert all(len(l.self_attn.q_proj._forward_hooks) == 0 for l in body.layers)
    with Session(model, 64) as sess:
        sess.append(blocks[0].ids[:1, :7])
        sess.admit("second", loaded)
        assert torch.isfinite(sess.append(blocks[0].ids[:1, 7:], "second")).all()


def test_failed_calibration_leaves_peft_state_unchanged():
    m = model_pair("llama")
    before = [p.requires_grad for p in m.parameters()]

    def blocks():
        yield Block(torch.randint(0, 90, (1, 9)), 6)
        yield Block(torch.ones(1, 5, dtype=torch.long), 5)

    with pytest.raises(ValueError, match="prefix"):
        calibrate(m, "second", blocks())
    with pytest.raises(ValueError, match="At least one"):
        calibrate(m, "second", [])
    assert m.active_adapter == "first"
    assert before == [p.requires_grad for p in m.parameters()]
    with Session(m, 64):
        with pytest.raises(ValueError, match="Session"):
            calibrate(m, "second", blocks())


def test_two_streams_have_equal_weight_after_normalization():
    from value_frames import calibrate_budgeted

    model = model_pair("qwen3")
    first = Block(torch.randint(0, 90, (1, 16)), 7)
    second = Block(torch.randint(0, 90, (1, 13)), 10)
    a = calibrate(model, "second", [first], second=[second], rank=3)
    # Duplicating just one entire stream cannot change its relative weight.
    b = calibrate(model, "second", [second, second, second], second=[first], rank=3)
    c = calibrate_budgeted(model, "second", [first], second=[second], ceiling=64, max_head_rank=3)
    for z in (b, c.values):
        torch.testing.assert_close(a.mat, z.mat)
        torch.testing.assert_close(a.bias, z.bias)
    with pytest.raises(ValueError, match="At least one"):
        calibrate(model, "second", [first], second=[])
