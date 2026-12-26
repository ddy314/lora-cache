"""Reference GQA decoder. Cache axes are layer, K/V, batch, KV head, time, channel."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.nn.attention.bias import causal_lower_right
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Decoder:
    def __init__(self, name, experts=(), dtype=torch.bfloat16, device="cuda"):
        self.name, self.dtype, self.device = name, dtype, device
        path = ROOT / "tmp/models" / name
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                path,
                dtype=dtype,
                device_map=device,
                attn_implementation="sdpa",
                local_files_only=True,
                use_safetensors=True,
            )
            .eval()
            .requires_grad_(False)
        )
        self.body = self.model.model
        cfg = self.model.config
        assert cfg.model_type in ("qwen2", "qwen3", "llama")
        assert not getattr(cfg, "use_sliding_window", False)
        self.h, self.g = cfg.num_key_value_heads, cfg.num_attention_heads // cfg.num_key_value_heads
        self.d, self.n = self.body.layers[0].self_attn.head_dim, len(self.body.layers)
        self.adapters = {"base": {}}
        self.weights = {}
        for name in experts:
            if name != "base":
                self.load(name)

    def load(self, name):
        path = ROOT / "tmp/models" / name
        cfg = json.loads((path / "adapter_config.json").read_text())
        if self.name == "q7":
            assert cfg["base_model_name_or_path"] == "Qwen/Qwen2.5-7B-Instruct"
        assert not any(
            cfg.get(f)
            for f in (
                "rank_pattern",
                "alpha_pattern",
                "use_dora",
                "use_rslora",
                "fan_in_fan_out",
                "modules_to_save",
                "lora_bias",
            )
        )
        assert cfg["bias"] == "none" and cfg["peft_type"] == "LORA"
        state = load_file(str(path / "adapter_model.safetensors"), device="cpu")
        blocks = {}
        for key, a in state.items():
            if not key.endswith(".lora_A.weight"):
                continue
            b = state[key.replace("lora_A.", "lora_B.")]
            layer = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            mod = self.model.get_submodule(layer)
            assert a.shape == (cfg["r"], mod.in_features) and b.shape == (mod.out_features, cfg["r"])
            blocks[mod] = (
                a.to(self.device, self.dtype),
                b.to(self.device, self.dtype),
                cfg["lora_alpha"] / cfg["r"],
            )
        assert 2 * len(blocks) == len(state) and len(blocks) > 0
        self.adapters[name] = blocks

    def cache(self, b, t):
        return torch.empty((self.n, 2, b, self.h, t, self.d), device=self.device, dtype=self.dtype)

    def positions(self, t, offset=0):
        pos = torch.arange(t, device=self.device)[None, :] + offset
        c, s = self.body.rotary_emb(self.body.embed_tokens.weight, pos)
        return c[:, None], s[:, None]

    @staticmethod
    def project(module, x, blocks):
        if module not in blocks:
            return module(x)
        pair = blocks[module]
        if len(pair) == 2:
            return F.linear(x, pair[0], pair[1])
        a, b, scale = pair
        return module(x) + F.linear(F.linear(x, a), b) * scale

    def forward(
        self,
        ids,
        name="base",
        cache=None,
        start=0,
        *,
        read=None,
        initial=None,
        hidden=False,
        save_input=None,
        save_query=None,
        pos=None,
        mask=None,
        slot=None,
    ):
        """Append a block, never write a past cache row. Optional head maps implement a basis change."""
        b, t = ids.shape
        if initial is not None:
            assert start == 0 and read is None and slot is None
        if cache is None:
            assert start == 0
            cache = self.cache(b, t)
        assert cache.shape[2] == b and start + t <= cache.shape[-2]
        if slot is not None:
            assert t == 1 and mask is not None and pos is not None
        blocks = self.adapters[name]
        x = self.body.embed_tokens(ids)
        c, s = self.positions(t, start) if pos is None else pos
        causal = not start and t > 1 and mask is None
        if start and t > 1 and mask is None:
            mask = causal_lower_right(t, t + start)

        def heads(m, z, norm=None):
            p = self.project(m, z, blocks).view(b, t, -1, self.d)
            return (p if norm is None else norm(p)).transpose(1, 2)

        for i, layer in enumerate(self.body.layers):
            att = layer.self_attn
            z = layer.input_layernorm(x)
            if save_input is not None:
                save_input(i, z)
            q = rotate(heads(att.q_proj, z, getattr(att, "q_norm", None)), c, s)
            k = rotate(heads(att.k_proj, z, getattr(att, "k_norm", None)), c, s)
            v = heads(att.v_proj, z)
            if save_query is not None:
                save_query(i, q)
            if read is not None:
                q, k, v = read.encode(i, q, k, v)
            if slot is None:
                ck, cv = cache[i, 0, :, :, : start + t, :], cache[i, 1, :, :, : start + t, :]
                ck[:, :, start:].copy_(k)
                if initial is None:
                    cv[:, :, start:].copy_(v)
                else:
                    cv.copy_(initial.encode(i, q, k, v)[2])
                    cv = v.contiguous()
            else:
                ck, cv = cache[i, 0], cache[i, 1]
                ck.index_copy_(2, slot, k)
                cv.index_copy_(2, slot, v)
            if mask is not None and type(mask) is torch.Tensor and self.g > 1:
                # Each group shares a KV head. Fold queries into the sequence
                # dimension to keep a padded batch from expanding the KV cache.
                qq = q.reshape(b, self.h, self.g * t, self.d)
                mm = mask if t == 1 else mask.repeat(1, 1, self.g, 1)
                y = F.scaled_dot_product_attention(qq, ck, cv, attn_mask=mm).reshape_as(q)
            else:
                y = F.scaled_dot_product_attention(
                    q, ck, cv, attn_mask=mask, is_causal=causal, enable_gqa=(self.g != 1)
                )
            if read is not None:
                y = read.decode(i, y)
            x = x + self.project(att.o_proj, y.transpose(1, 2).reshape(b, t, -1), blocks)
            m = layer.mlp
            z = layer.post_attention_layernorm(x)
            x = x + self.project(
                m.down_proj,
                m.act_fn(self.project(m.gate_proj, z, blocks)) * self.project(m.up_proj, z, blocks),
                blocks,
            )
        return (self.body.norm(x) if hidden else self.body.norm(x[:, -1:])), cache

    def logits(self, x):
        return self.model.lm_head(x).float()
