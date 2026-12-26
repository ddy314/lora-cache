"""Calibrate a local PEFT LoRA on a stream of prefix / suffix JSON objects."""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from value_frames import Block, calibrate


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
    frame = calibrate(model, "expert", blocks(tok, args.input, args.stride), rank=args.rank)
    frame.save(args.out)
    print("Saved", args.out, tuple(frame.mat.shape))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "adapter", "input", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--stride", type=int, default=1)
    main(p.parse_args())
