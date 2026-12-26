"""Compare independent PEFT inference, eager append, role switches and folded weights."""

import argparse
import importlib.metadata

import torch

from src.corpus import stream
from src.decoder import Decoder
from src.methods import scores
from src.online import LiveCache, compile_projections, from_disk
from src.records import emit
from src.tasks import experts


def diff(ref, got):
    return dict(
        max=(ref - got).abs().max().item(), **{k: v.mean().item() for k, v in scores(ref, got).items()}
    )


@torch.inference_mode()
def run(a):
    names = experts(a.model)
    dec = Decoder(a.model, names)
    data = stream(dec.tok, 72, 512)[-2:].to(dec.device)
    ids = data[:, :208]
    native = {}
    report = dict(
        model=a.model,
        backbone=dict(),
        adapters={},
        device=torch.cuda.get_device_name(),
        sizes=[112, 32, 32, 32],
        peft=importlib.metadata.version("peft"),
    )
    for who in ["base"] + names:
        h, kv = dec.forward(ids, who, hidden=True)
        native[who] = dec.logits(h[:, -16:])
        if who == "base":
            continue
        frame = from_disk(dec, who)
        live = LiveCache(dec, ids.shape[1], len(ids))
        live.admit(who, frame)
        x = live.append(ids[:, :112], who)
        h0, kv0 = dec.forward(ids[:, :112], who)
        first_equal = torch.equal(x, h0) and torch.equal(live.occupied[:, 0], kv0[:, 0])
        for i in range(dec.n):
            enc = ((kv0[i, 1].float() - frame.bias[i]) @ frame.inv[i]).to(dec.dtype)
            first_equal &= torch.equal(enc, live.occupied[i, 1])
        assert first_equal
        h1, _ = dec.forward(ids[:, 112:], who, kv, 112, hidden=True)
        y = live.append(ids[:, 112:], who, hidden=True)
        z = diff(dec.logits(h1[:, -16:]), dec.logits(y[:, -16:]))
        dec.adapters["fold"] = compile_projections(dec, who, frame)
        fold, _ = dec.forward(ids, "fold", hidden=True)
        r = diff(native[who], dec.logits(fold[:, -16:]))
        del dec.adapters["fold"]
        info = dict(prefix_equal=first_equal, self=z, fold=r)
        report["adapters"][who] = info
        print(who, info)
    # Introduce each new reader after the previous write.
    live = LiveCache(dec, ids.shape[1], len(ids))
    original = live.kv.data_ptr()
    virtual = []
    pos = 0
    changes = []
    for who, width in zip([names[0], names[1], names[2], names[0]], report["sizes"]):
        if who not in live.frames:
            live.admit(who, from_disk(dec, who))
        old = live.occupied.clone()
        chunk = ids[:, pos : pos + width]
        z = live.append(chunk, who, hidden=True)
        assert torch.equal(live.occupied[..., :pos, :], old)
        assert live.kv.data_ptr() == original
        # Direct per-row translation, with all intermediate histories kept
        # in the original writers' native coordinates for this oracle only.
        tmp = dec.cache(len(ids), pos + width)
        for i, j, src, block in virtual:
            tmp[:, 0, :, :, i:j].copy_(block[:, 0])
            tr = live.frames[who].rebase(live.frames[src])
            tmp[:, 1, :, :, i:j].copy_(tr.read(block[:, 1]))
        v, _ = dec.forward(chunk, who, tmp, pos, hidden=True)
        virtual.append((pos, pos + width, who, tmp[..., pos:, :].clone()))
        pos += width
        changes.append(diff(dec.logits(v[:, -16:]), dec.logits(z[:, -16:])))
    report.update(virtual=changes, one_allocation=True, prefix_unchanged=True)
    from peft import PeftModel

    for j, who in enumerate(names):
        path = f"tmp/models/{who}"
        if j == 0:
            adapted = PeftModel.from_pretrained(
                dec.model, path, adapter_name=who, is_trainable=False, autocast_adapter_dtype=False
            ).eval()
        else:
            adapted.load_adapter(
                path, adapter_name=who, is_trainable=False, autocast_adapter_dtype=False
            )
        adapted.set_adapter(who)
        # Preserve the backbone's FP32 rotary frequency buffers.
        for key, parameter in adapted.named_parameters():
            if ".lora_" in key:
                parameter.data = parameter.data.to(dec.dtype)
        assert dec.body.rotary_emb.inv_freq.dtype == torch.float32
        adapted.eval()
        logits = adapted(ids, use_cache=True, logits_to_keep=16).logits.float()
        res = diff(native[who], logits)
        print("PEFT", who, res)
        report["adapters"][who]["peft"] = res
        assert res["kl"] < 0.005
    emit(f"{a.model}/parity.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    run(p.parse_args())
