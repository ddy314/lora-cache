"""Cache a once-per-adapter calibration pass, plus an independent numerical check."""

import argparse
import hashlib
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from src.corpus import stream
from src.decoder import Decoder
from src.records import emit


@torch.inference_mode()
def main(args):
    dec = Decoder(args.model, args.experts)
    dest = Path(args.root) / args.model
    dest.mkdir(parents=True, exist_ok=True)
    ids = stream(dec.tok, args.count, args.length).to(dec.device)
    audit = dict(
        model=args.model,
        token_sha256=hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        shape=list(ids.shape),
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
    )
    ref = dec.model.model(ids[:2], use_cache=True)
    hidden, cache = dec.forward(ids[:2], hidden=True)
    err = hidden.float() - ref.last_hidden_state.float()
    audit["hf_hidden_max"] = err.abs().max().item()
    audit["hf_cos"] = (
        torch.nn.functional.cosine_similarity(hidden.float(), ref.last_hidden_state.float(), dim=-1)
        .mean()
        .item()
    )
    gold = dec.logits(ref.last_hidden_state[:, -8:])
    audit["hf_logit_max"] = (gold - dec.logits(hidden[:, -8:])).abs().max().item()
    print("reference", audit, flush=True)
    assert audit["hf_cos"] > 0.999
    _, cache = dec.forward(ids[:2, :-8], cache=cache)
    suffix, _ = dec.forward(ids[:2, -8:], "base", cache, args.length - 8, hidden=True)
    audit["append_logit_max"] = (gold - dec.logits(suffix)).abs().max().item()
    print("append", audit["append_logit_max"], flush=True)
    # Changing the GEMM and attention shapes can change BF16 rounding in
    # either implementation. Compare like-for-like with HF's own split path.
    hf_cache = dec.body(ids[:2, :-8], use_cache=True).past_key_values
    hf_append = dec.logits(
        dec.body(ids[:2, -8:], past_key_values=hf_cache, use_cache=True).last_hidden_state
    )
    lp = hf_append.log_softmax(-1)
    for name, z in [("hf_split", gold), ("impl_split", dec.logits(suffix))]:
        lq = z.log_softmax(-1)
        audit[name + "_kl"] = (lp.exp() * (lp - lq)).sum(-1).mean().item()
        audit[name + "_max"] = (hf_append - z).abs().max().item()
    print("matched append", audit, flush=True)
    assert audit["impl_split_kl"] < 0.02
    emit(f"{args.model}/calibration.json", audit)
    if args.audit_only:
        return
    for expert in ["base", *args.experts]:
        t = time.monotonic()
        for i, batch in enumerate(ids.split(args.batch)):
            if i < args.start_batch:
                continue
            path = dest / f"{expert}_{i:03d}.safetensors"
            if path.exists() and not args.force:
                prev = load_file(str(path))
                if torch.equal(prev["ids"], batch.cpu()):
                    continue
            _, cache = dec.forward(batch, expert)
            save_file({"kv": cache.cpu(), "ids": batch.cpu()}, str(path) + ".tmp")
            os.replace(str(path) + ".tmp", path)
            if i % 4 == 0:
                print(expert, i, round(time.monotonic() - t, 2), flush=True)
        print(
            expert, "done", round(time.monotonic() - t, 2), torch.cuda.max_memory_allocated(), flush=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("experts", nargs="*")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--start-batch", type=int, default=0)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--count", type=int, default=72)
    p.add_argument("--root", default="tmp/cal")
    p.add_argument("--force", action="store_true")
    p.add_argument("--audit-only", action="store_true")
    main(p.parse_args())
