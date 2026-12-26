"""End-to-end checks on small, seeded Transformers models. No network or accelerator."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
from types import SimpleNamespace

from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from src.batch import ServingBatch
from src.decoder import Decoder
from src.online import LiveCache, compile_projections
from src.ragged import Ragged
from value_frames import Session, Values


def tiny(family="llama"):
    torch.manual_seed(77)
    cfg, cls = (LlamaConfig, LlamaForCausalLM) if family == "llama" else (Qwen3Config, Qwen3ForCausalLM)
    config = cfg(
        vocab_size=90,
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        head_dim=8,
        max_position_embeddings=256,
    )
    config._attn_implementation = "sdpa"
    return cls(config).eval().requires_grad_(False)


def coordinates():
    v = torch.randn(3, 2, 8, 8) * 0.065 + torch.eye(8)
    return Values.create(v, torch.randn(3, 2, 1, 8) * 0.05)


def toy(family="llama"):
    d = Decoder.__new__(Decoder)
    d.model = tiny(family)
    d.body = d.model.model
    d.n, d.h, d.g, d.d = 3, 2, 2, 8
    d.dtype, d.device = torch.float32, "cpu"
    d.tok = SimpleNamespace(eos_token_id=89)
    d.adapters = {"base": {}}
    for name in ("a", "b", "c"):
        layers = {}
        for mod in d.body.layers.modules():
            if isinstance(mod, torch.nn.Linear):
                layers[mod] = (
                    torch.randn(3, mod.in_features) * 0.06,
                    torch.randn(mod.out_features, 3) * 0.06,
                    2.0,
                )
        d.adapters[name] = layers
    return d


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@torch.inference_mode()
def test_virtual_materialization_and_fold(family):
    d = toy(family)
    length = 25
    ids = torch.randint(0, 90, (2, length))
    gold = d.body(ids, use_cache=True).last_hidden_state
    torch.testing.assert_close(d.forward(ids, hidden=True)[0], gold, atol=2e-5, rtol=2e-5)
    bank = {name: coordinates() for name in "abc"}
    cache = LiveCache(d, length, 2)
    static = LiveCache(d, length, 2)
    earlier = []
    pointer = cache.kv.data_ptr()
    pos = 0
    for step, (name, size) in enumerate(zip("abca", [8, 5, 1, 11])):
        if name not in cache.frames:
            cache.admit(name, bank[name])
            d.adapters["c" + name] = compile_projections(d, name, bank[name])
            static.admit("c" + name, None)
        chunk = ids[:, pos : pos + size]
        snapshot = cache.occupied.clone()
        got = cache.append(chunk, name, hidden=True)
        folded = static.append(chunk, "c" + name, hidden=True)
        assert torch.equal(cache.kv[..., :pos, :], snapshot)
        assert cache.kv.data_ptr() == pointer
        tmp = d.cache(2, pos + size)
        for j, k, other, hist in earlier:
            tmp[:, 0, :, :, j:k] = hist[:, 0]
            moved = bank[name].rebase(bank[other]).read(hist[:, 1])
            tmp[:, 1, :, :, j:k] = moved
        expected = d.forward(chunk, name, tmp, pos, hidden=True)[0]
        earlier.append((pos, pos + size, name, tmp[..., pos:, :].clone()))
        torch.testing.assert_close(got, expected, atol=4e-5, rtol=4e-5)
        torch.testing.assert_close(got, folded, atol=4e-5, rtol=4e-5)
        pos += size


@torch.inference_mode()
def test_masked_ragged_conversations():
    d = toy()
    bank = {name: coordinates() for name in "ab"}
    grouped = Ragged(d, 2, 32, bank)
    alone = [LiveCache(d, 32) for _ in range(2)]
    for a in alone:
        for name, f in bank.items():
            a.admit(name, f)
    for name, sizes in zip("aba", [(6, 13), (3, 1), (5, 4)]):
        blocks = [torch.randint(0, 90, (n,)).tolist() for n in sizes]
        h = grouped.append(blocks, name)
        for j, ids in enumerate(blocks):
            z = alone[j].append(torch.tensor([ids]), name, hidden=True)
            torch.testing.assert_close(h[j, : len(ids)], z[0], atol=4e-5, rtol=4e-5)


@torch.inference_mode()
def test_batched_generation_and_rewind():
    d = toy("qwen3")
    identity = Values.identity(3, 2, 8)
    fs = {name: coordinates() for name in "ab"}
    bank = {"frame": fs, "self": fs, "ident": {k: identity for k in "ab"}}
    tags = ["native", "raw", "frame", "tail4", "pre", "neutral", "rebase", "self"]
    sim = ServingBatch(d, "b", bank, tags, 2, 12, 10, graph=False)
    ids = torch.randint(0, 90, (2, 12))
    lens = torch.tensor([9, 12])
    cue = torch.randint(0, 90, (2, 3))
    sim.prefix(ids, lens, "a")
    frozen = sim.view("frame").clone()
    greedy = sim.generate(cue, 6)
    assert torch.equal(sim.view("frame"), frozen)
    hs = sim.block(cue).view(len(tags), 2, 3, -1)
    for j, n in enumerate(lens):
        for tag in ["native", "frame", "raw", "tail4", "self", "pre", "neutral", "rebase"]:
            pre = d.cache(1, int(n) + 10)
            source = {"native": "b", "self": "b", "neutral": "base", "rebase": "base"}.get(tag, "a")
            frame = fs if tag in ("self", "frame") else {}

            def capture(i, z):
                att = d.body.layers[i].self_attn
                from src.decoder import rotate

                c, s = d.positions(int(n))
                key = d.project(att.k_proj, z, d.adapters["b"]).reshape(1, int(n), 2, 8)
                v = d.project(att.v_proj, z, d.adapters["b"]).reshape(1, int(n), 2, 8)
                pre[i, 0, :, :, :n] = rotate(att.k_norm(key).transpose(1, 2), c, s)
                pre[i, 1, :, :, :n] = v.transpose(1, 2)

            if tag in ("pre", "rebase"):
                d.forward(ids[j : j + 1, :n], source, save_input=capture)
            else:
                d.forward(ids[j : j + 1, :n], source, pre, initial=frame.get(source))
            if tag == "tail4":
                d.forward(ids[j : j + 1, n - 4 : n], "b", pre, int(n) - 4)
            h, _ = d.forward(cue[j : j + 1], "b", pre, int(n), read=frame.get("b"), hidden=True)
            torch.testing.assert_close(hs[tags.index(tag), j], h[0], atol=4e-5, rtol=4e-5)
            for u in range(greedy.shape[-1]):
                token = d.logits(h[:, -1:]).argmax(-1)
                assert int(token) == int(greedy[tags.index(tag), j, u])
                h, _ = d.forward(token, "b", pre, int(n) + 3 + u, read=frame.get("b"))


@pytest.mark.parametrize("family", ["llama", "qwen3"])
def test_peft_static_handoff(family):
    lm = tiny(family)
    cfg = peft.LoraConfig(
        r=2,
        lora_alpha=4,
        target_modules=["v_proj", "o_proj", "k_proj", "q_proj"],
        init_lora_weights=False,
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(lm, cfg, adapter_name="writer")
    model.add_adapter("reader", cfg)
    model.eval()
    ids = torch.randint(1, 80, (1, 18))
    active = model.active_adapter
    with torch.no_grad():
        fresh = model(ids, use_cache=True).logits[:, -1]
    original = [p.requires_grad for p in model.parameters()]
    with Session(model, 64) as s:
        s.admit("writer", coordinates())
        got = s.append(ids, "writer")
        torch.testing.assert_close(got, fresh, atol=4e-5, rtol=4e-5)
        prior = [
            (z.data_ptr(), z[:, :, : s.length].clone())
            for l in s.cache.layers
            for z in (l.keys, l.values)
        ]
        s.admit("reader", coordinates())
        s.append(ids[:, :5], "reader")
        s.append(ids[:, :1], None)
        s.append(ids[:, :2], "writer")
        tensors = [z for l in s.cache.layers for z in (l.keys, l.values)]
        for (ptr, old), now in zip(prior, tensors, strict=True):
            assert ptr == now.data_ptr() and torch.equal(old, now[:, :, :18])
        with pytest.raises(ValueError):
            s.append(ids.repeat(1, 5), "writer")
        with pytest.raises(KeyError):
            s.append(ids, "other")
        with pytest.raises(RuntimeError):
            with Session(model, 128):
                pass
    assert active == model.active_adapter
    assert original == [p.requires_grad for p in model.parameters()]
    with torch.no_grad():
        assert torch.equal(fresh, model(ids, use_cache=True).logits[:, -1])


@pytest.mark.parametrize("family", ["llama", "qwen3"])
@pytest.mark.parametrize("targets", [["v_proj"], ["o_proj"], ["v_proj", "o_proj"]])
def test_late_projection_wrappers(family, targets):
    """An arriving adapter can wrap a projection that was a bare Linear at prefill."""

    def config(names):
        return peft.LoraConfig(
            r=2,
            lora_alpha=4,
            target_modules=names,
            init_lora_weights=False,
            task_type="CAUSAL_LM",
        )

    model = peft.get_peft_model(tiny(family), config(["q_proj"]), adapter_name="writer").eval()
    writer, reader = coordinates(), coordinates()
    ids = torch.randint(1, 80, (1, 17))
    with Session(model, 32) as late:
        late.admit("writer", writer)
        late.append(ids[:, :10], "writer")
        old = [(l.values.data_ptr(), l.values[:, :, :10].clone()) for l in late.cache.layers]
        model.add_adapter("reader", config(targets))
        model.eval()
        late.admit("reader", reader)
        late_logits = late.append(ids[:, 10:], "reader")
        for (p, v), layer in zip(old, late.cache.layers, strict=True):
            assert p == layer.values.data_ptr() and torch.equal(v, layer.values[:, :, :10])
    with Session(model, 32) as ready:
        ready.admit("writer", writer)
        ready.admit("reader", reader)
        ready.append(ids[:, :10], "writer")
        ready_logits = ready.append(ids[:, 10:], "reader")
    torch.testing.assert_close(late_logits, ready_logits, rtol=0, atol=0)
    for a, b in zip(late.cache.layers, ready.cache.layers, strict=True):
        assert torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
