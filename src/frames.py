"""Per-head affine coordinates. Matrices act on rows on the right."""

from dataclasses import dataclass

import torch

from value_frames.core import fit


@dataclass
class Frame:
    # Axes [layer, 2, head, dim, dim], [layer, 2, head, 1, dim].
    mat: torch.Tensor
    bias: torch.Tensor
    inv: torch.Tensor

    @classmethod
    def make(cls, mat, bias):
        return cls(mat, bias, torch.linalg.inv(mat.double()).to(mat.dtype))

    @classmethod
    def from_moments(cls, mom, rank=8, lam=0.05, cap=0.65, center=True, kind="rrr"):
        m, b, _ = fit(mom, rank, lam, cap, center, kind)
        return cls.make(m, b)

    def to(self, device, dtype=torch.float32):
        return Frame(*(z.to(device=device, dtype=dtype) for z in (self.mat, self.bias, self.inv)))

    def subset(self, part):
        if part == "kv":
            return self
        m, b = self.mat.clone(), self.bias.clone()
        for j, n in enumerate("kv"):
            if n not in part:
                m[:, j] = torch.eye(m.shape[-1], device=m.device, dtype=m.dtype)
                b[:, j] = 0
        return Frame.make(m, b)

    def rebase(self, writer):
        # Row transform from writer-native to this reader's native coordinates.
        m = writer.inv @ self.mat
        return Frame.make(m, self.bias - writer.bias @ m)

    def materialize(self, cache):
        return (cache.float() @ self.mat.unsqueeze(2) + self.bias.unsqueeze(2)).to(cache.dtype)

    def canonicalize(self, cache):
        return ((cache.float() - self.bias.unsqueeze(2)) @ self.inv.unsqueeze(2)).to(cache.dtype)

    def encode(self, i, q, k, v):
        b, h, t, d = k.shape
        typ = q.dtype
        qr = q.reshape(b, h, -1, d).to(self.mat.dtype) @ self.mat[i, 0].mT
        kr = (k.to(self.mat.dtype) - self.bias[i, 0]) @ self.inv[i, 0]
        vr = (v.to(self.mat.dtype) - self.bias[i, 1]) @ self.inv[i, 1]
        return qr.reshape_as(q).to(typ), kr.to(typ), vr.to(typ)

    def decode(self, i, out):
        b, _, _, d = out.shape
        z = out.reshape(b, self.mat.shape[2], -1, d).to(self.mat.dtype)
        return (z @ self.mat[i, 1] + self.bias[i, 1]).reshape_as(out).to(out.dtype)
