"""A batch of conversations with one mutable frontier and immutable occupied pages."""

import torch


class Ragged:
    def __init__(self, dec, b, capacity, bank=None):
        self.d = dec
        self.b = b
        self.bank = bank or {}
        self.span = 0
        self.kv = dec.cache(b, capacity).zero_()
        self.length = torch.zeros((b, 1), device=dec.device, dtype=torch.long)
        self.valid = torch.zeros((b, capacity), device=dec.device, dtype=torch.bool)
        self.index = torch.arange(capacity, device=dec.device)

    def append(self, blocks, who, pad=None, save_query=None):
        d = self.d
        lens = list(map(len, blocks))
        n = pad or max(lens)
        if len(blocks) != self.b or min(lens) <= 0 or max(lens) > n or self.span + n > len(self.index):
            raise ValueError((lens, self.span, n, len(self.index)))
        ids = torch.zeros((self.b, n), dtype=torch.long)
        for j, x in enumerate(blocks):
            ids[j, : len(x)] = torch.tensor(x)
        ids = ids.to(d.device)
        end = self.span + n
        add = torch.tensor(lens, device=d.device)[:, None]
        self.valid[:, self.span : end] = self.index[:n] < add
        frame = self.bank.get(who)
        if self.span == 0:
            out, _ = d.forward(ids, who, self.kv, hidden=True, initial=frame, save_query=save_query)
        else:
            seen = self.index[:end] <= self.index[self.span : end, None]
            mask = self.valid[:, None, None, :end] & seen
            pos = d.positions(n, self.length)
            out, _ = d.forward(
                ids,
                who,
                self.kv,
                self.span,
                read=frame,
                hidden=True,
                pos=pos,
                mask=mask,
                save_query=save_query,
            )
        self.span = end
        self.length.add_(add)
        return out

    def snapshot(self):
        return self.kv[..., : self.span, :].clone()

    def unchanged(self, old):
        return torch.equal(old, self.kv[..., : old.shape[-2], :])

    def greedy(self, last, who, limit, stop=4):
        """Append generated tokens, including EOS for completed rows. Ignore later padding."""
        d = self.d
        if self.span + limit > len(self.index):
            raise ValueError("Insufficient cache capacity")
        eos = d.tok.eos_token_id
        tok = d.logits(last).argmax(-1)
        alive = torch.ones_like(tok, dtype=torch.bool)
        out = []
        for j in range(limit):
            out.append(tok)
            t = self.span
            self.valid[:, t : t + 1] = alive
            mask = self.valid[:, None, None, : t + 1]
            h, _ = d.forward(
                tok,
                who,
                self.kv,
                start=t,
                read=self.bank.get(who),
                mask=mask,
                pos=d.positions(1, self.length),
            )
            self.length.add_(alive)
            self.span += 1
            alive = alive & (tok != eos)
            if (j + 1) % stop == 0 and not alive.any().item():
                break
            tok = d.logits(h).argmax(-1)
        rows = torch.cat(out, 1).tolist()
        return [r[: r.index(eos) + 1] if eos in r else r for r in rows]


def final_hidden(h, blocks):
    loc = torch.tensor([len(x) - 1 for x in blocks], device=h.device)
    return h[torch.arange(len(blocks), device=h.device), loc][:, None, :]
