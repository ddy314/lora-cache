"""Train task specialists independently without cache-sharing objectives."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.corpus import train_examples
from src.records import emit


class Adapt(nn.Module):
    def __init__(self, m, rank):
        super().__init__()
        self.m = m
        self.a = nn.Parameter(torch.empty(rank, m.in_features, device=m.weight.device))
        self.b = nn.Parameter(torch.zeros(m.out_features, rank, device=m.weight.device))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.m(x) + 2 * F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


def prepare(tok, task, seed, count, limit):
    data = list(train_examples(task))
    random.Random(seed).shuffle(data)
    examples = []
    for key, prompt, answer in data:
        x = tok.encode(prompt, add_special_tokens=False)
        if len(x) >= limit:
            continue
        y = tok.encode(answer + "<|im_end|>", add_special_tokens=False)
        if not 2 <= len(y) or len(x) + len(y) > limit:
            continue
        examples.append((key, x, y))
        if len(examples) == count:
            break
    assert len(examples) == count, (len(examples), count)
    return examples


def run(a, *, device="cuda"):
    adapter_name = a.name or f"{a.model}-{a.task}"
    if Path(adapter_name).name != adapter_name or adapter_name in {".", ".."}:
        raise ValueError("Expected a single directory name for the trained adapter")
    save = Path("tmp/models") / adapter_name
    if (save / "adapter_model.safetensors").exists() or (save / "adapter_config.json").exists():
        raise FileExistsError(f"Use a fresh directory or choose another --name for {save}")
    torch.manual_seed(a.seed)
    path = Path("tmp/models") / a.model
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    examples = prepare(tok, a.task, a.seed, a.steps * a.batch, a.limit)
    size = lambda x: len(x[1]) + len(x[2])
    batches = [sorted(examples, key=size)[i : i + a.batch] for i in range(0, len(examples), a.batch)]
    random.Random(a.seed + 1).shuffle(batches)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map=device,
        attn_implementation="sdpa",
        local_files_only=True,
        use_safetensors=True,
    ).requires_grad_(False)
    model.train()
    if a.checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    names = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if a.all_linear:
        names += ["up_proj", "gate_proj", "down_proj"]
    mods = {}
    for layer_name, m in list(model.named_modules()):
        if layer_name.split(".")[-1] in names:
            mods[layer_name] = Adapt(m, a.rank)
            model.set_submodule(layer_name, mods[layer_name])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, fused=device == "cuda")
    print(
        "trainable",
        sum(p.numel() for p in params),
        "range",
        min(map(size, examples)),
        max(map(size, examples)),
    )
    start = time.monotonic()
    losses = []
    totals = []
    for step, batch in enumerate(batches):
        lr = a.lr * min(1, (step + 1) / 8) * (0.55 + 0.45 * math.cos(math.pi * step / a.steps))
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        count = sum(len(y) for _, _, y in batch)
        chunk = max(1, min(a.batch, a.max_tokens // max(map(size, batch))))
        total = torch.zeros((), device=device)
        for j in range(0, len(batch), chunk):
            sub = batch[j : j + chunk]
            length = max(map(size, sub))
            ids = torch.zeros((len(sub), length), dtype=torch.long)
            rows, pos, target = [], [], []
            for k, (_, x, y) in enumerate(sub):
                ids[k, : len(x) + len(y)] = torch.tensor(x + y)
                rows.extend([k] * len(y))
                pos.extend(range(len(x) - 1, len(x) + len(y) - 1))
                target += y
            hidden = model.model(ids.to(device), use_cache=False).last_hidden_state
            z = hidden[torch.tensor(rows, device=device), torch.tensor(pos, device=device)]
            loss = (
                F.cross_entropy(
                    model.lm_head(z).float(), torch.tensor(target, device=device), reduction="sum"
                )
                / count
            )
            loss.backward()
            total += loss.detach()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(total.item())
        totals.append(count)
        if not step % 10 or step == len(batches) - 1:
            print(
                step,
                round(time.monotonic() - start, 2),
                round(sum(losses[-10:]) / len(losses[-10:]), 4),
                torch.cuda.max_memory_allocated() if device == "cuda" else 0,
                flush=True,
            )
    save.mkdir(exist_ok=True, parents=True)
    state = {
        f"base_model.model.{n}.lora_{k}.weight": val.detach().cpu()
        for n, b in mods.items()
        for k, val in [("A", b.a), ("B", b.b)]
    }
    save_file(state, str(save / "adapter_model.safetensors"), metadata={"format": "pt"})
    base = json.loads(Path("configs/assets.json").read_text())[a.model]["repo"]
    config = dict(
        peft_type="LORA",
        r=a.rank,
        lora_alpha=2 * a.rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=names,
        task_type="CAUSAL_LM",
        base_model_name_or_path=base,
        inference_mode=True,
    )
    (save / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    emit(
        f"{a.model}/train/{save.name}.json",
        dict(
            args=vars(a),
            loss=losses,
            tokens=totals,
            parameters=sum(p.numel() for p in params),
            examples=[x[0] for x in examples],
            sha256=hashlib.sha256((save / "adapter_model.safetensors").read_bytes()).hexdigest(),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("task", choices=["sql", "tool", "qa"])
    p.add_argument("--name")
    p.add_argument("--seed", type=int, default=1203)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, default=768)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--all-linear", action="store_true")
    p.add_argument("--checkpoint", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    device = vars(args).pop("device")
    run(args, device=device)
