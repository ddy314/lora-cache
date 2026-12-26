"""Run a late-admission smoke test on unmodified Hugging Face attention."""

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from value_frames import Session


def snapshot(session):
    items = [v for layer in session.cache.layers for v in [layer.keys, layer.values]]
    return [(v.data_ptr(), v[:, :, : session.length].clone()) for v in items]


def preserved(session, old):
    items = [v for layer in session.cache.layers for v in [layer.keys, layer.values]]
    assert len(items) == len(old) and items
    return all(
        v.data_ptr() == p and torch.equal(v[:, :, : before.shape[2]], before)
        for v, (p, before) in zip(items, old)
    )


def demo(root, device):
    root = Path(root)
    base = root / "models" / "q05"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(
        base,
        dtype=dtype,
        device_map=device,
        attn_implementation="sdpa",
        use_safetensors=True,
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(
        lm, root / "models" / "q05-tool", adapter_name="tool", autocast_adapter_dtype=False
    ).eval()

    def tokens(text):
        return tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)

    prompt = (
        "<|im_start|>system\nUse the passages to answer the question. Give only the short answer, without explanation."
        "<|im_end|>\n<|im_start|>user\nA conference is held in Chengdu, China. "
        "The registration desk opens at noon.\n\nQuestion: Which city hosts the conference?<|im_end|>\n"
    )
    ids = tokens(prompt)
    with torch.inference_mode():
        baseline = model(ids, logits_to_keep=1, use_cache=True).logits.clone()
    with Session(model, capacity=256) as session:
        session.admit("tool", root / "frames/q05/q05-tool.safetensors")
        session.append(ids, "tool")
        before = snapshot(session)
        # Load the second LoRA only after the first expert has finished writing.
        model.load_adapter(
            root / "models/q05-qa", adapter_name="qa", is_trainable=False, autocast_adapter_dtype=False
        )
        session.admit("qa", root / "frames/q05/q05-qa.safetensors")
        assert preserved(session, before)
        next_logits = session.append(tokens("<|im_start|>assistant\n"), "qa")
        output = []
        for _ in range(16):
            item = next_logits.argmax(-1, keepdim=True)
            next_logits = session.append(item, "qa")
            if item.item() == tok.eos_token_id:
                break
            output.append(item.item())
        assert preserved(session, before)
        print("Answer", tok.decode(output))
        after = snapshot(session)
        session.append(tokens("\n<|im_start|>user\nWhen does the desk open?"), "tool")
        assert preserved(session, after)
        print("Preserved all earlier K and V entries across two handoffs.", session.length, "tokens.")
    with torch.inference_mode():
        restored = model(ids, logits_to_keep=1, use_cache=True).logits
    assert model.active_adapter == "tool" and torch.equal(restored, baseline)
    print("Restored the original adapter and output.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="tmp")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = p.parse_args()
    demo(args.root, args.device)
