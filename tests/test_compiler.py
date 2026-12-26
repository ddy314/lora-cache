"""The exported adapter must work with vanilla PEFT and a standard causal cache."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from transformers import StaticCache

from src.online import fold_layer
from tests.test_calibration import model_pair
from tests.test_network import tiny
from value_frames import Session, Values, compile_adapter
from value_frames.compiler import fold_factors


def coords(n, h, d, k, typ):
    left = torch.randn(n, h, d, k, dtype=typ) * 0.12
    right = torch.randn(n, h, k, d, dtype=typ) * 0.15
    return Values.create(
        torch.eye(d, dtype=typ) + left @ right, torch.randn(n, h, 1, d, dtype=typ) * 0.02
    )


@pytest.mark.parametrize("groups", [1, 2, 7])
@pytest.mark.parametrize("use_bias", [False, True])
def test_rank_and_bias(groups, use_bias):
    torch.manual_seed(920)
    h, d, k = 3, 10, 4
    typ = torch.float64
    wv = torch.randn(h * d, 57, dtype=typ)
    wo = torch.randn(57, groups * h * d, dtype=typ)
    bv = torch.randn(h * d, dtype=typ) if use_bias else None
    bo = torch.randn(57, dtype=typ) if use_bias else None
    z = coords(1, h, d, k, typ)
    dense = fold_layer(wv, bv, wo, bo, z.mat[0], z.bias[0], z.inv[0], groups)
    low = fold_factors(wv, bv, wo, z.mat[0], z.bias[0], groups, k)
    for (w, c), (new, new_c), (a, b, add), r in zip(
        ((wv, bv), (wo, bo)), dense, low, (h * k, h * groups * k), strict=True
    ):
        assert a.shape[0] == b.shape[1] == r
        torch.testing.assert_close(w + b @ a, new, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close((c if use_bias else 0.0) + add, new_c, rtol=1e-11, atol=1e-11)
    with pytest.raises(ValueError, match="rank"):
        fold_factors(wv, bv, wo, z.mat[0], z.bias[0], groups, 1)


@pytest.mark.filterwarnings("ignore:.*lora_bias.*(base layer|has no bias).*")
@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_reload_and_switch_without_hooks(family, tmp_path):
    model = model_pair(family)
    bank = {key: coords(3, 2, 8, 3, torch.float32) for key in ("first", "second")}
    ids = [torch.randint(0, 90, (1, n)) for n in (8, 3, 2, 5)]
    order = ("first", "second", "first", "second")
    for k, m in bank.items():
        ranks = compile_adapter(model, k, m, tmp_path / k, rank=3)
        assert set(ranks.values()) == {2, 8, 14}
    with Session(model, 32) as s:
        for k, v in bank.items():
            s.admit(k, v)
        expected = [s.append(x, k) for k, x in zip(order, ids, strict=True)]
    # Re-create the same base. This path never calls Session or the reference decoder.
    bare = tiny(family)
    ready = peft.PeftModel.from_pretrained(bare, tmp_path / "first", adapter_name="one").eval()
    ready.load_adapter(tmp_path / "second", adapter_name="two")
    ready.eval()
    cache = StaticCache(config=ready.config, max_cache_len=32)
    n = 0
    with torch.inference_mode():
        for x, k, gold in zip(ids, order, expected, strict=True):
            ready.set_adapter("one" if k == "first" else "two")
            pos = torch.arange(x.shape[1]) + n
            out = ready(
                input_ids=x,
                use_cache=True,
                past_key_values=cache,
                cache_position=pos,
                position_ids=pos[None],
                logits_to_keep=1,
            )
            assert out.past_key_values is cache
            torch.testing.assert_close(out.logits[:, -1], gold, atol=5e-5, rtol=5e-5)
            n += x.shape[1]
            for l, r in zip(cache.layers, s.cache.layers, strict=True):
                for a, b in [(l.keys, r.keys), (l.values, r.values)]:
                    torch.testing.assert_close(a[:, :, :n], b[:, :, :n], atol=4e-5, rtol=5e-5)


@pytest.mark.filterwarnings("ignore:.*lora_bias.*(base layer|has no bias).*")
@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("ceiling", [2, 4, 9])
def test_variable_rank_budget_export(family, ceiling, tmp_path):
    from value_frames import Block, calibrate_budgeted

    model = model_pair(family)
    blocks = [Block(torch.randint(0, 90, (1, 22)), 10)]
    result = calibrate_budgeted(model, "first", blocks, ceiling=ceiling, max_head_rank=4)
    assert result.ranks.shape == (3, 2)
    sizes = compile_adapter(model, "first", result.values, tmp_path / "budget", rank=result.ranks)
    assert max(sizes.values()) <= ceiling
    for i, r in enumerate(result.ranks.sum(-1).tolist()):
        for k, extra in [("v", r), ("o", 2 * r)]:
            assert sizes[f"model.layers.{i}.self_attn.{k}_proj"] == 2 + extra
    if ceiling == 4:
        assert torch.all(result.ranks.max(-1).values == 1)
        with pytest.raises(ValueError, match="rank"):
            compile_adapter(
                model, "first", result.values, tmp_path / "bad", rank=torch.zeros_like(result.ranks)
            )
    with Session(model, 32) as s:
        s.admit("first", result.values)
        s.append(blocks[0].ids[:, :12])
        expected = s.append(blocks[0].ids[:, 12:], "first")
    ready = peft.PeftModel.from_pretrained(tiny(family), tmp_path / "budget").eval()
    cache = StaticCache(config=ready.config, max_cache_len=32)
    with torch.inference_mode():
        with ready.disable_adapter():
            ready(
                input_ids=blocks[0].ids[:, :12],
                use_cache=True,
                past_key_values=cache,
                cache_position=torch.arange(12),
            )
        y = ready(
            input_ids=blocks[0].ids[:, 12:],
            use_cache=True,
            past_key_values=cache,
            cache_position=torch.arange(12, 22),
        ).logits
        torch.testing.assert_close(y[:, -1], expected, atol=5e-5, rtol=5e-5)
