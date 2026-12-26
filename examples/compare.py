"""Compare four ways to answer a delayed question with public Qwen LoRAs.

From the project root, run
    python scripts/fetch.py q7 tool rag
    python -m examples.compare
The small calibration sample makes this a functional example, independent
of the paper's full benchmark calibration. No training or Drive mount.
"""

import argparse
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from examples.calibrate_peft import blocks
from scripts.compiled import diff, load
from scripts.peft_documents import METHODS, truncate
from scripts.peft_timing import measure
from value_frames import calibrate_budgeted, compile_adapter

NOTICE = (
    "The first train for the field trip leaves at 9:15 from platform 3. "
    "A change was announced on Friday. The same train will now leave from "
    "platform 8 at its original departure time. Platform 3 is closed for repairs."
)


def tokens(tok, args):
    doc = args.document.read_text(encoding="utf-8") if args.document else NOTICE
    if not doc.strip() or not args.question.strip():
        raise ValueError("Supply a nonempty document and a question")
    prefix = (
        "<|im_start|>system\nUse the passages to answer the question. "
        "Give only the short answer, without explanation.<|im_end|>\n<|im_start|>user\n" + doc
    )
    cue = "\n\nQuestion: " + args.question + "<|im_end|>\n<|im_start|>assistant\n"
    return tuple(
        tok(part, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
        for part in (prefix, cue)
    )


def run(args, directory):
    if args.steps < 1 or args.chunk < 1:
        raise ValueError("Use positive output and chunk lengths")
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    prefix, cue = tokens(tok, args)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    sources = {"n0": args.writer, "n1": args.reader}
    lm = load(args.base, sources, args.device, dtype)
    if lm.config.model_type != "qwen2":
        raise ValueError("This example uses the Qwen2.5 chat template")
    if prefix.shape[1] + cue.shape[1] + args.steps > lm.config.max_position_embeddings:
        raise ValueError("The document, question and output exceed the model context window")
    frames = {}
    for i, name in enumerate(sources):
        # No pair examples. Each regression observes just one adapter and the frozen base.
        fit = calibrate_budgeted(lm, name, blocks(tok, args.blocks, 1), ceiling=args.ceiling)
        frames[name] = fit.values.to(args.device)
        dest = directory / ("writer" if i == 0 else "reader")
        ranks = compile_adapter(lm, name, fit.values, dest, rank=fit.ranks)
        print(dest.name, sources[name], "maximum exported rank", max(ranks.values()), flush=True)
    for i, role in enumerate(("writer", "reader")):
        lm.load_adapter(
            directory / role,
            adapter_name=f"f{i}",
            is_trainable=False,
            autocast_adapter_dtype=False,
            local_files_only=True,
        )
    lm.eval()
    print("Document tokens including the chat header:", prefix.shape[1])
    print("Question:", args.question)
    print("Method      KL (millinats)    TV (%)    Exact    Answer")
    logits = {}
    reference = None
    for kind in METHODS:
        _, seq = measure(lm, frames, prefix, cue, kind, args, True, first_logits=logits)
        ids = truncate(seq, tok.eos_token_id)
        if kind == "replay":
            reference = ids
        scores = diff(logits["replay"], logits[kind])
        text = tok.decode(ids, skip_special_tokens=True).strip()
        same = "yes" if ids == reference else "no"
        print(
            f"{kind:<10s} {1000 * scores['kl']:>14.4f} {100 * scores['tv']:>9.3f} {same:>8s}    {text}"
        )
    print("All three reuse paths preserved prefix addresses, keys and values.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run the verification example without Python optimization")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("tmp/models/q7"))
    p.add_argument("--writer", type=Path, default=Path("tmp/models/tool"))
    p.add_argument("--reader", type=Path, default=Path("tmp/models/rag"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--document", type=Path, help="A UTF-8 document, without the question")
    p.add_argument("--question", default="Which platform should the group use now?")
    p.add_argument("--blocks", type=Path, default=Path("examples/blocks.jsonl"))
    p.add_argument(
        "--steps", type=int, default=16, help="Maximum output length including the stop token"
    )
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--ceiling", type=int, default=64)
    p.add_argument("--export", type=Path, help="Keep the two compiled adapters in a new directory")
    args = p.parse_args()
    if args.export is not None:
        args.export.mkdir(parents=True, exist_ok=False)
        run(args, args.export)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            run(args, Path(tmp))
