"""Running the model one step at a time for several sequences at once.

The engine keeps every layer's attention keys and values for the tokens it has already read (a key-value cache), so
each new token is one pass over one position. The cache has a fixed number of slots, one sequence per slot, each with
its own length: sequences of different lengths are decoded together, and a finished one can be replaced without
disturbing the others. That is what lets the scheduler start a waiting request the moment any slot frees.

This is the engine of my llm-inference-engine repository, where each part is measured on its own.
"""

from __future__ import annotations

import weakref

import torch
from torch.nn import functional as F

from .model import rotary

_FLIPPED = weakref.WeakKeyDictionary()


def flipped(model):
    """Each weight matrix of the model copied and stored the other way round, (in, out), for multiply. Made once per
    model, and made again for a new engine if a weight has changed since."""
    versions = tuple(p._version for p in model.parameters())
    kept = _FLIPPED.get(model)
    if kept is None or kept[0] != versions:
        kept = versions, {name: p.detach().t().contiguous() for name, p in model.named_parameters() if p.dim() == 2}
        _FLIPPED[model] = kept
    return kept[1]


def multiply(x, weight, other=None):
    """x @ weight.T for a weight stored (out, in), as nn.Linear stores it. On the laptop CPU where this was measured,
    a product with the weight stored that way is quick for one row of x and slows down sharply from two rows on, while
    a copy stored (in, out) does not. So one row uses the weight, and more rows use the copy when
    there is one."""
    if other is None or x.numel() == x.shape[-1]:
        return F.linear(x, weight)
    return x @ other


class Engine:
    def __init__(self, model, slots=1, capacity=None, flip=True):
        """flip: use the weight copies stored the other way round for passes over more than one row (see multiply)."""
        self.model = model.eval()
        copies = flipped(model) if flip else {}
        self.copies = [{part: copies.get(f"blocks.{i}.{part}.weight") for part in ("attention.qkv", "attention.out", "ffn.gate", "ffn.up", "ffn.down")}
                       for i in range(len(model.blocks))]
        self.unembed = copies.get("embed.weight")
        c = model.config
        self.capacity = capacity or c.context
        if self.capacity > c.context:
            raise ValueError(f"the model was trained on at most {c.context} positions")
        shape = (c.layers, slots, c.heads, self.capacity, c.width // c.heads)
        self.keys, self.values = torch.zeros(shape), torch.zeros(shape)
        self.length = torch.zeros(slots, dtype=torch.long)

    @torch.no_grad()
    def forward(self, tokens, slots=None, counts=None):
        """Read tokens (n, t) into slots (n,), default all. Row i's tokens continue slot i's sequence; counts (n,) says
        how many of each row's tokens are real when the rows are padded to a common t. Returns logits (n, t, vocab):
        logits[i, j] predicts the token after row i's token j."""
        m = self.model
        tokens = torch.as_tensor(tokens)
        n, t = tokens.shape
        slots = torch.arange(len(self.length)) if slots is None else torch.as_tensor(slots)
        counts = torch.full((n,), t) if counts is None else torch.as_tensor(counts)
        start = self.length[slots]
        if int((start + counts).max()) > self.capacity:
            raise ValueError("a sequence would outgrow the cache")
        position = (start[:, None] + torch.arange(t)).clamp(max=self.capacity - 1)          # (n, t); padding may run past the end
        longest = int((start + t).clamp(max=self.capacity).max())
        cos, sin = m.cos[position][:, None], m.sin[position][:, None]                         # (n, 1, t, half)
        allowed = torch.arange(longest)[None, None, None, :] <= position[:, None, :, None]   # each query sees itself and before
        rows = slots[:, None].expand(n, t)
        whole = n == len(self.length) and bool((slots == torch.arange(n)).all())
        x = m.embed(tokens)
        for layer, block in enumerate(m.blocks):
            other = self.copies[layer]
            h = block.norm1(x)
            qkv = multiply(h, block.attention.qkv.weight, other["attention.qkv"])
            q, k, v = qkv.view(n, t, 3, m.config.heads, -1).permute(2, 0, 3, 1, 4)
            q, k = rotary(q, cos, sin), rotary(k, cos, sin)
            self.keys[layer][rows, :, position] = k.transpose(1, 2)                           # (n, t, heads, dim)
            self.values[layer][rows, :, position] = v.transpose(1, 2)
            seen_k = self.keys[layer, :, :, :longest] if whole else self.keys[layer, slots, :, :longest]
            seen_v = self.values[layer, :, :, :longest] if whole else self.values[layer, slots, :, :longest]
            y = F.scaled_dot_product_attention(q, seen_k, seen_v, attn_mask=allowed)
            x = x + multiply(y.transpose(1, 2).reshape(n, t, -1), block.attention.out.weight, other["attention.out"])
            h, ffn = block.norm2(x), block.ffn                                                 # the feed-forward layer, as in model.FeedForward
            gate, up = multiply(h, ffn.gate.weight, other["ffn.gate"]), multiply(h, ffn.up.weight, other["ffn.up"])
            x = x + multiply(F.silu(gate) * up, ffn.down.weight, other["ffn.down"])
        self.length[slots] = start + counts
        return multiply(m.norm(x), m.embed.weight, self.unembed)                  # tied input and output embeddings

    def rewind(self, slot, length):
        """Forget everything after the first `length` tokens of a slot (the cache is simply overwritten later)."""
        self.length[slot] = length

    def release(self, slot):
        self.length[slot] = 0
