"""Calibrate a local PEFT LoRA on a stream of prefix / suffix JSON objects."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from value_frames import Block, calibrate, calibrate_budgeted, compile_adapter


def blocks(tok, source, stride):
    with source.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            left, right = (tok.encode(row[k], add_special_tokens=False) for k in ["prefix", "suffix"])
            if not left or not right:
                raise ValueError(f"Line {i} has an empty prefix or suffix")
            yield Block(torch.tensor([left + right], dtype=torch.long), len(left), stride)


def main(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a new output path: {args.out}")
    if args.compile is not None and (
        args.compile.exists()
        or args.compile.resolve() in [args.out.resolve(), *args.out.resolve().parents]
        or args.out.resolve() in args.compile.resolve().parents
    ):
        raise FileExistsError("Choose a separate, new directory for the PEFT export")
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(
        args.base,
        local_files_only=True,
        device_map=args.device,
        dtype=dtype,
        attn_implementation="sdpa",
        use_safetensors=True,
    )
    model = PeftModel.from_pretrained(
        lm, args.adapter, local_files_only=True, adapter_name="expert", autocast_adapter_dtype=False
    ).eval()
    stream = blocks(tok, args.input, args.stride)
    second = blocks(tok, args.second, args.stride) if args.second is not None else None
    if args.ceiling is None:
        frame = calibrate(model, "expert", stream, second=second, rank=args.rank)
        ranks = args.rank
    else:
        plan = calibrate_budgeted(
            model, "expert", stream, second=second, ceiling=args.ceiling, max_head_rank=args.rank
        )
        frame, ranks = plan.values, plan.ranks
    frame.save(args.out)
    print("Saved", args.out, tuple(frame.mat.shape))
    if args.compile is not None:
        saved = compile_adapter(model, "expert", frame, args.compile, rank=ranks)
        print("Saved PEFT adapter", args.compile, "with projection ranks", sorted(set(saved.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "adapter", "input", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--second", type=Path, help="Optional second JSONL stream with equal weight")
    p.add_argument("--compile", type=Path, help="Export a standard PEFT adapter into a new directory")
    p.add_argument("--ceiling", type=int, help="Maximum rank of V and O, including native LoRA")
    p.add_argument("--rank", type=int, default=8, help="Maximum frame rank per KV head")
    p.add_argument("--stride", type=int, default=1)
    main(p.parse_args())
