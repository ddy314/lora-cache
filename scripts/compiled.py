"""Round-trip real frames through vanilla PEFT with no intervention in attention."""

import argparse
import gc
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

from src.corpus import stream
from src.records import emit
from src.tasks import experts
from value_frames import Session, compile_adapter


def diff(ref, observed):
    # Explicit hooks and compiled FP32 paths can agree below FP32 KL precision.
    p = ref.double().log_softmax(-1)
    q = observed.double().log_softmax(-1)
    return dict(
        max=float((ref - observed).abs().max()),
        kl=float((p.exp() * (p - q)).sum(-1).mean()),
        tv=float(0.5 * (p.exp() - q.exp()).abs().sum(-1).mean()),
        flip=float((ref.argmax(-1) != observed.argmax(-1)).double().mean()),
    )


def load(model_path, folders, device, dtype):
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        use_safetensors=True,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )
    for i, (name, folder) in enumerate(folders.items()):
        if i == 0:
            model = PeftModel.from_pretrained(
                base, folder, adapter_name=name, is_trainable=False, autocast_adapter_dtype=False
            )
        else:
            model.load_adapter(
                folder, adapter_name=name, is_trainable=False, autocast_adapter_dtype=False
            )
    for key, p in model.named_parameters():
        if ".lora_" in key:
            p.data = p.data.to(dtype)
    return model.eval()


def snapshot(cache, n):
    return [
        (x.data_ptr(), x[:, :, :n].detach().cpu().clone())
        for layer in cache.layers
        for x in (layer.keys, layer.values)
    ]


def ensure_unchanged(cache, prior):
    for layer, (ptr, values) in zip(
        [x for l in cache.layers for x in (l.keys, l.values)], prior, strict=True
    ):
        assert layer.data_ptr() == ptr and torch.equal(layer[:, :, : values.shape[2]].cpu(), values)


@torch.inference_mode()
def hooked(model, name, blocks, schedule):
    outputs = []
    with Session(model, 512) as session:
        for role in set(schedule):
            session.admit(role, Path("tmp/frames") / name / (role + ".safetensors"))
        for token, role in zip(blocks, schedule, strict=True):
            outputs.append(session.append(token, role))
    return torch.cat(outputs)


@torch.inference_mode()
def vanilla(model, blocks, schedule):
    cache = StaticCache(config=model.config, max_cache_len=512)
    old = []
    start = 0
    logits = []
    for token, role in zip(blocks, schedule, strict=True):
        model.set_adapter(role)
        pos = start + torch.arange(token.shape[1], device=token.device)
        out = model(
            input_ids=token,
            past_key_values=cache,
            use_cache=True,
            position_ids=pos[None],
            cache_position=pos,
            logits_to_keep=1,
        )
        assert out.past_key_values is cache
        if old:
            ensure_unchanged(cache, old)
        start += token.shape[1]
        old = snapshot(cache, start)
        logits.append(out.logits[:, -1].float())
    return torch.cat(logits)


def run(a, dest):
    dtype = torch.float32 if a.device == "cpu" else torch.bfloat16
    roles = experts(a.model)[:3]
    path = Path("tmp/models") / a.model
    model = load(path, {k: path.parent / k for k in roles}, a.device, dtype)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    report = {"args": vars(a), "backbone": a.model, "dtype": str(dtype), "experts": {}}
    source = a.model
    allocation = None
    if getattr(a, "compact", False):
        source = a.model + "-select64"
        allocation = json.loads((Path("results") / a.model / "compression.json").read_text())["experts"]
    for name in roles:
        t0 = perf_counter()
        folder = dest / name
        ranks = compile_adapter(
            model,
            name,
            Path("tmp/frames") / source / (name + ".safetensors"),
            folder,
            rank=8 if allocation is None else allocation[name]["cases"]["select64"]["ranks"],
        )
        if allocation is not None:
            plan = allocation[name]["cases"]["select64"]
            assert max(ranks.values()) <= 64
            for i, (v, o) in enumerate(zip(plan["v"], plan["o"], strict=True)):
                for key, n in (("v", v), ("o", o)):
                    assert ranks[f"model.layers.{i}.self_attn.{key}_proj"] == n
        report["experts"][name] = dict(
            ranks=sorted(set(ranks.values())),
            seconds=perf_counter() - t0,
            bytes=(folder / "adapter_model.safetensors").stat().st_size,
        )
        print(name, report["experts"][name], flush=True)
    ids = stream(tok, 72, 512)[-a.count :].to(a.device)
    report["input_sha256"] = hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest()
    sizes = [128, 64, 96, 32, 80, 48, 32, 32]
    units = []
    for i, row in enumerate(ids):
        order = [roles[(j + i) % 3] for j in range(len(sizes))]
        units.append((row[None, :].split(sizes, dim=1), order))
    reference = [hooked(model, source, blocks, order) for blocks, order in units]
    del model
    gc.collect()
    if a.device == "cuda":
        torch.cuda.empty_cache()
    ordinary = load(path, {k: dest / k for k in roles}, a.device, dtype)
    outcomes = [vanilla(ordinary, blocks, order) for blocks, order in units]
    report["sites"] = len(units) * len(sizes)
    report["sizes"] = sizes
    report["prefix_unchanged"] = True
    report["comparison"] = diff(torch.cat(reference), torch.cat(outcomes))
    print("Unmodified PEFT relative to explicit frame hooks", report["comparison"])
    emit(Path(a.model) / ("compiled64.json" if allocation is not None else "compiled.json"), report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["q05", "q7"])
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--count", type=int, default=8, choices=range(1, 9))
    p.add_argument("--save", action="store_true", help="Keep the compiled adapters under tmp/compiled")
    p.add_argument("--compact", action="store_true", default=argparse.SUPPRESS)
    a = p.parse_args()
    if a.save:
        run(
            a,
            Path("tmp/compiled") / (a.model + "-select64" if getattr(a, "compact", False) else a.model),
        )
    else:
        with tempfile.TemporaryDirectory() as folder:
            run(a, Path(folder))
