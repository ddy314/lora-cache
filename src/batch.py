"""Batched asynchronous handoff. Only rows for newly processed tokens are written."""

import torch

from src.decoder import rotate


class RowFrames:
    """Different coordinates for different rows of a batch of the same specialist."""

    def __init__(self, frames, b, groups):
        self.b = b
        self.groups = groups
        self.m, self.bias, self.inv = [
            torch.stack([getattr(f, k) for f in frames], 1).unsqueeze(2) for k in ("mat", "bias", "inv")
        ]

    def encode(self, i, q, k, v):
        w = v.float().view(-1, self.b, *v.shape[1:])
        e = (w - self.bias[i]) @ self.inv[i]
        return q, k, e.view_as(v).to(v.dtype)

    def decode(self, i, out):
        h, d = self.m.shape[3], self.m.shape[-1]
        z = out.reshape(-1, self.b, h, out.shape[2] * self.groups, d).float()
        return (z @ self.m[i] + self.bias[i]).view_as(out).to(out.dtype)


def projected(dec, expert, target, c, s):
    def capture(i, z):
        layer = dec.body.layers[i].self_attn
        b, t, _ = z.shape
        k = dec.project(layer.k_proj, z, dec.adapters[expert]).reshape(b, t, dec.h, dec.d)
        if hasattr(layer, "k_norm"):
            k = layer.k_norm(k)
        v = dec.project(layer.v_proj, z, dec.adapters[expert]).reshape(b, t, dec.h, dec.d)
        target[i, 0].copy_(rotate(k.transpose(1, 2), c, s))
        target[i, 1].copy_(v.transpose(1, 2))

    return capture


class ServingBatch:
    def __init__(self, dec, reader, bank, methods, b, length, extra, graph=True):
        self.dec, self.reader, self.bank = dec, reader, bank
        self.methods = methods
        self.b, self.length, self.extra = b, length, extra
        self.nb = b * len(methods)
        self.cache = dec.cache(self.nb, length + extra)
        self.cache.zero_()
        self.graph = None
        self.use_graph = graph
        self.steps = torch.arange(length + extra, device=dec.device)
        self.cursor = torch.tensor([length], device=dec.device)
        self.last = torch.zeros((self.nb, 1), dtype=torch.long, device=dec.device)
        self.lens = torch.full((self.nb, 1), length, dtype=torch.long, device=dec.device)
        self.eos = dec.tok.eos_token_id
        self.first = methods.index("native")
        if any(tag in bank for tag in methods):
            fs = [bank[tag if tag in bank else "ident"][reader] for tag in methods]
            self.frames = RowFrames(fs, b, dec.g)
        else:
            self.frames = None

    def view(self, tag):
        i = self.methods.index(tag)
        return self.cache[:, :, i * self.b : (i + 1) * self.b, :, : self.length]

    def prefix(self, ids, lens, writer):
        b, p = ids.shape
        assert (b, p) == (self.b, self.length)
        self.lens.copy_(lens[:, None].repeat(len(self.methods), 1))
        self.cache.zero_()
        c, s = self.dec.positions(p)

        def prefill(which, name, tag):
            capture = (
                projected(self.dec, self.reader, self.view(tag), c, s) if tag in self.methods else None
            )
            temp = self.view(which) if which in self.methods else self.dec.cache(b, p)
            self.dec.forward(ids, name, cache=temp, save_input=capture, pos=(c, s))
            return temp

        native = prefill("native", self.reader, None)
        raw = prefill("raw", writer, "pre")
        if any(tag in self.methods for tag in ("neutral", "rebase")):
            prefill("neutral", "base", "rebase")
        for tag in self.methods:
            if tag in ("native", "raw", "pre", "neutral", "rebase"):
                continue
            z = self.view(tag)
            if tag.startswith("tail"):
                n = int(tag[4:])
                assert 0 < n < p
                z.copy_(raw)
                offsets = lens[:, None] - n
                assert torch.all(offsets >= 0)
                tail = ids.gather(1, offsets + self.steps[:n])
                s = self.steps[: p + n]
                mask = (s < offsets) | (s >= p)
                mask = mask[:, None, None, :] & (s <= p + self.steps[:n, None])
                dst = self.cache[:, :, self.methods.index(tag) * b : (self.methods.index(tag) + 1) * b]
                self.dec.forward(
                    tail, self.reader, dst, p, pos=self.dec.positions(n, offsets), mask=mask
                )
                for j, end in enumerate(lens.tolist()):
                    z[:, :, j, :, end - n : end].copy_(dst[:, :, j, :, p : p + n])
            elif tag in self.bank:
                own = tag == "self"
                src = native if own else raw
                frame = self.bank[tag][self.reader if own else writer]
                z[:, 0].copy_(src[:, 0])
                # Use the concurrent raw prefix to simulate independent writer
                # encodings. Do this once, on the writer side of the handoff.
                for i in range(self.dec.n):
                    v = src[i, 1]
                    z[i, 1].copy_((v.float() - frame.bias[i]) @ frame.inv[i])
            else:
                raise ValueError(tag)

    def block(self, tokens):
        """Read over a right-padded prompt and append unpadded continuation tokens."""
        t = tokens.shape[1]
        ids = tokens.repeat(len(self.methods), 1)
        pos = self.dec.positions(t, self.lens)
        s = self.steps[: self.length + t]
        mask = (s < self.lens) | (s >= self.length)
        mask = mask[:, None, None, :] & (s <= self.length + self.steps[:t, None])
        z, _ = self.dec.forward(
            ids, self.reader, self.cache, self.length, read=self.frames, hidden=True, pos=pos, mask=mask
        )
        return z

    def step(self):
        pos = self.dec.positions(1, self.lens + self.cursor - self.length)
        s = self.steps
        mask = (s < self.lens) | ((s >= self.length) & (s <= self.cursor))
        z, _ = self.dec.forward(
            self.last,
            self.reader,
            self.cache,
            slot=self.cursor,
            read=self.frames,
            pos=pos,
            mask=mask[:, None, None, :],
        )
        tok = self.dec.logits(z).argmax(-1)
        self.last.copy_(tok)
        self.cursor.add_(1)

    def warm(self):
        if not self.use_graph or self.graph is not None:
            return
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.cursor.fill_(self.length)
            self.step()
            self.step()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.step()
        torch.cuda.current_stream().wait_stream(stream)

    def generate(self, cue, limit, stop=4):
        assert self.extra >= cue.shape[1] + limit
        self.warm()
        z = self.block(cue)
        self.last.copy_(self.dec.logits(z[:, -1:]).argmax(-1))
        self.cursor.fill_(self.length + cue.shape[1])
        outputs = [self.last.clone()]
        done = self.last == self.eos
        for i in range(1, limit):
            if self.graph is None:
                self.step()
            else:
                self.graph.replay()
            outputs.append(self.last.clone())
            done.logical_or_(self.last == self.eos)
            if (i + 1) % stop == 0 and done.all().item():
                break
        return torch.cat(outputs, 1).view(len(self.methods), self.b, -1)
