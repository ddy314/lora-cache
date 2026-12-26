"""A document is read before the question arrives. Only Transformers, PEFT and PyTorch."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache

BANK = Path("tmp/compiled/q05-select64")


@torch.inference_mode()
def run(args):
    if args.max_tokens < 1 or args.chunk < 1:
        raise ValueError("The chunk and output sizes must be positive")
    doc = (
        args.document.read_text(encoding="utf-8")
        if args.document is not None
        else "A conference is held in Chengdu, China. The registration desk opens at noon."
    )
    tok = AutoTokenizer.from_pretrained(args.base, local_files_only=True)

    def encode(text):
        return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)

    prefix = encode(
        "<|im_start|>system\nUse the passages to answer the question. "
        "Give only the short answer, without explanation.<|im_end|>\n<|im_start|>user\n" + doc
    )
    question = encode("\n\nQuestion: " + args.question + "<|im_end|>\n<|im_start|>assistant\n")
    base = AutoModelForCausalLM.from_pretrained(
        args.base,
        device_map=args.device,
        dtype=torch.bfloat16 if args.device == "cuda" else torch.float32,
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
    )
    capacity = prefix.shape[1] + question.shape[1] + args.max_tokens
    if capacity > base.config.max_position_embeddings:
        raise ValueError("The document, question and answer would exceed the context window")
    lm = PeftModel.from_pretrained(
        base, args.writer, adapter_name="writer", local_files_only=True, autocast_adapter_dtype=False
    ).eval()
    lm.load_adapter(
        args.reader, adapter_name="reader", local_files_only=True, autocast_adapter_dtype=False
    )
    cache = StaticCache(config=lm.config, max_cache_len=capacity)
    pos = 0

    def append(ids):
        nonlocal pos
        positions = pos + torch.arange(ids.shape[1], device=args.device)
        result = lm(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            cache_position=positions,
            position_ids=positions[None],
            logits_to_keep=1,
        )
        assert result.past_key_values is cache
        pos += ids.shape[1]
        return result.logits[:, -1].argmax(-1, keepdim=True)

    lm.set_adapter("writer")
    for part in prefix.split(args.chunk, dim=1):
        append(part)

    # This optional, off-device snapshot is only for the demonstration's equality test.
    def tensors():
        return [t for l in cache.layers for t in (l.keys, l.values)]

    end = pos
    if args.verify:
        prior = [(x.data_ptr(), x[:, :, :end].cpu().clone()) for x in tensors()]
    lm.set_adapter("reader")
    token = append(question)
    answer = []
    for step in range(args.max_tokens):
        if token.item() == tok.eos_token_id:
            break
        answer.append(token.item())
        if step + 1 < args.max_tokens:
            token = append(token)
    print(tok.decode(answer, skip_special_tokens=True))
    if args.verify:
        for tensor, (ptr, snapshot) in zip(tensors(), prior, strict=True):
            assert tensor.data_ptr() == ptr and torch.equal(tensor[:, :, :end].cpu(), snapshot)
        print(f"All {end} prefix positions stayed in place and unchanged.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path("tmp/models/q05"))
    p.add_argument("--writer", type=Path, default=BANK / "q05-tool")
    p.add_argument("--reader", type=Path, default=BANK / "q05-qa")
    p.add_argument("--document", type=Path, help="Local UTF-8 document, using the Qwen chat format")
    p.add_argument("--question", default="Which city hosts the conference?")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    run(p.parse_args())
