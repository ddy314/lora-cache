"""Shared row coordinates and a reduced-rank fit from sufficient statistics."""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


@dataclass
class Values:
    mat: torch.Tensor
    bias: torch.Tensor
    inv: torch.Tensor

    @classmethod
    def create(cls, mat, bias):
        return cls(mat, bias, torch.linalg.inv(mat.double()).to(mat.dtype))

    @classmethod
    def identity(cls, n, h, d):
        mat = torch.eye(d).expand(n, h, d, d).contiguous()
        return cls(mat, torch.zeros(n, h, 1, d), mat)

    def to(self, device, dtype=torch.float32):
        return Values(*(v.to(device=device, dtype=dtype) for v in (self.mat, self.bias, self.inv)))

    def rebase(self, writer):
        mat = writer.inv @ self.mat
        return Values(mat, self.bias - writer.bias @ mat, self.inv @ writer.mat)

    def encode(self, i, q, k, v):
        return q, k, ((v.to(self.mat.dtype) - self.bias[i]) @ self.inv[i]).to(v.dtype)

    def decode(self, i, out):
        b, _, _, d = out.shape
        z = out.reshape(b, self.mat.shape[1], -1, d).to(self.mat.dtype)
        return (z @ self.mat[i] + self.bias[i]).reshape_as(out).to(out.dtype)

    def write(self, v):
        return ((v.to(self.mat.dtype) - self.bias[:, None]) @ self.inv[:, None]).to(v.dtype)

    def read(self, v):
        return (v.to(self.mat.dtype) @ self.mat[:, None] + self.bias[:, None]).to(v.dtype)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({"mat": self.mat.cpu().contiguous(), "bias": self.bias.cpu().contiguous()}, str(path))

    @classmethod
    def load(cls, path):
        z = load_file(str(path))
        return cls.create(z["mat"], z["bias"])


def _whiten(mom, lam, center):
    sx, sy, xx, xy, yy = (mom[k].double() for k in ("x", "y", "xx", "xy", "yy"))
    if center:
        xx = xx - sx.mT @ sx
        xy = xy - sx.mT @ sy
        yy = yy - sy.mT @ sy
    eye = torch.eye(xx.shape[-1], dtype=xx.dtype, device=xx.device)
    reg = lam * xx.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True).unsqueeze(-1)
    l = torch.linalg.cholesky(xx + reg * eye)
    c = torch.linalg.solve_triangular(l, xy - xx, upper=False)
    u, s, v = torch.linalg.svd(c, full_matrices=False)
    return sx, sy, eye, reg, xx, xy, l, c, u, s, v


def fit(mom, rank=8, lam=0.05, cap=0.65, center=True, kind="rrr"):
    """Fit Y = X + X D + b with optional reduced rank and a safe inverse."""
    sx, sy, eye, reg, xx, xy, l, c, u, s, v = _whiten(mom, lam, center)
    if kind == "naive":
        u, _, _ = torch.linalg.svd(
            torch.linalg.solve_triangular(l.mT, c, upper=True), full_matrices=False
        )
        full = torch.linalg.solve_triangular(l.mT, c, upper=True)
        z = u[..., :, :rank]
        delta = z @ (z.mT @ full)
    elif kind == "orthogonal":
        u, _, v = torch.linalg.svd(xy + reg * eye, full_matrices=False)
        delta = u @ v - eye
    elif kind == "rrr":
        low = (u[..., :, :rank] * s[..., :rank].unsqueeze(-2)) @ v[..., :rank, :]
        delta = torch.linalg.solve_triangular(l.mT, low, upper=True)
    elif kind == "complex":
        # Project onto independent scale-rotation blocks in the split-half RoPE layout.
        d = xx.shape[-1] // 2
        a = xy.diagonal(dim1=-2, dim2=-1)
        b = (xy[..., :d, d:] - xy[..., d:, :d]).diagonal(dim1=-2, dim2=-1)
        diag = xx.diagonal(dim1=-2, dim2=-1)
        den = diag[..., :d] + diag[..., d:] + 2 * reg.squeeze(-1)
        co = (a[..., :d] + a[..., d:] + 2 * reg.squeeze(-1)) / den
        si = b / den
        co, si = co.diag_embed(), si.diag_embed()
        delta = torch.cat([torch.cat([co, si], -1), torch.cat([-si, co], -1)], -2) - eye
    else:
        raise ValueError(kind)
    if cap is not None and rank:
        op = torch.linalg.matrix_norm(delta, ord=2)
        delta = delta / torch.clamp_min(op[..., None, None] / cap, 1.0)
    mat = eye + delta
    bias = sy - sx @ mat if center else torch.zeros_like(sy)
    return mat.float(), bias.float(), s.float()
