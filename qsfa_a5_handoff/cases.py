"""Deterministic packed KV fixtures and an independent CPU oracle."""

import hashlib
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Case:
    name: str
    dtype: str
    rope: int
    mode: int
    stats: bool
    heads: int = 64
    qlens: tuple = (1,)
    length: int = 4096
    valid: int = 2048
    page: int = 128
    width: int = 0
    kind: str = "normal"
    perf: bool = False

    @property
    def tag(self):
        return f"{self.name}-{self.dtype}-r{self.rope}-h{self.heads}-m{self.mode}-s{int(self.stats)}"

    @property
    def columns(self):
        return self.width or math.ceil(self.length / self.page)

    @property
    def precompute(self):
        # Mirrors the dispatch predicate, not proof of the actual path.
        size = math.ceil(self.columns / 128) * 512 + 2048 * 12
        return (
            self.mode == 3
            and (self.dtype == "i8" or not self.rope)
            and not (self.page & (self.page - 1))
            and size <= 248 * 1024
            and not (self.heads > 64 and self.rope)
        )

    @property
    def old(self):
        return self.dtype == "fp8" and (self.heads <= 64 or self.heads == 128)


def matrix():
    for dt in ("fp8", "i8"):
        for r in (0, 64):
            for mode in (0, 3):
                for stats in (False, True):
                    yield Case("edge", dt, r, mode, stats, 12, (3, 1), 260, kind="edge")
            for h in (1, 8, 32, 64, 96, 128):
                yield Case("tail", dt, r, 0, True, h, (1,) * 7, 2050, kind="tail")
            for h in (64, 128):
                yield Case("merge", dt, r, 0, True, h, (1,) * 6, kind="merge")
                yield Case("split", dt, r, 3, False, h, (4,), kind="edge")
            for name, heads, qlens, n, k, dcp in (
                ("decode1", 64, (1,), 4096, 2048, False),
                ("decode32", 64, (1,) * 32, 32768, 2048, False),
                ("decode128", 64, (1,) * 128, 131072, 2048, False),
                ("tp8", 8, (1,) * 32, 8192, 2048, False),
                ("verify", 64, (4,) * 16, 8192, 2048, False),
                ("chunk", 64, (257, 256, 257, 256), 131072, 2048, False),
                ("expanded", 64, (1,) * 1040, 131072, 2048, False),
                ("dcp1", 64, (1,), 4096, 1024, True),
                ("dcp32", 64, (1,) * 32, 32768, 1024, True),
                ("dcp128", 64, (1,) * 128, 65536, 1024, True),
                ("dcpVerify", 64, (1,) * 64, 8192, 1024, True),
                ("dcpSkew", 64, (1,) * 8, 4096, 1792, True),
                ("dcpSplit", 128, (1,) * 4, 8192, 1024, True),
            ):
                yield Case(
                    name,
                    dt,
                    r,
                    0 if dcp or not r else 3,
                    dcp,
                    heads,
                    qlens,
                    n,
                    k,
                    perf=True,
                )
    for page in (16, 96, 128, 1024):
        yield Case(f"page{page}", "fp8", 0, 3, True, 64, (2,), 4096, 129, page)
    for width in (57344, 57345):
        yield Case(
            f"budget{width}", "i8", 64, 3, False, 64, (2,), 4096, 129, 128, width
        )


def make(c, rank=0):
    t = sum(c.qlens)
    b = len(c.qlens)
    g = torch.Generator().manual_seed(51239)
    q = (torch.randn(t, c.heads, 512 + c.rope, generator=g) * 0.5).bfloat16()
    g.manual_seed(927 + rank)
    pages = math.ceil(c.length / c.page)
    pools = min(b, 4)
    dtype = torch.uint8 if c.dtype == "fp8" else torch.int8
    kv = torch.empty(pages * pools, c.page, 1, 528 + 2 * c.rope, dtype=dtype)
    for block in kv.split(max(1, 8192 // c.page)):
        dims = block.shape[:3]
        x = torch.randn(*dims, 512, generator=g)
        block[..., :512] = (
            (x * 32).round().clamp(-128, 127).to(dtype)
            if c.dtype == "i8"
            else x.to(torch.float8_e4m3fn).view(dtype)
        )
        if c.rope:
            block[..., 512:-16] = (
                (torch.randn(*dims, 64, generator=g) * 0.4).bfloat16().view(dtype)
            )
        scales = (0.1 + 0.4 * torch.rand(*dims, 4, generator=g)) / (
            32 if c.dtype == "i8" else 1
        )
        block[..., -16:] = scales.view(dtype)
    table = torch.zeros(b, c.columns, dtype=torch.int32)
    table[:, :pages] = torch.randperm(
        pages * pools, generator=g, dtype=torch.int32
    ).view(pools, pages)[torch.arange(b) % pools]
    lens = [c.length] * b
    ids = torch.full((t, 1, 2048), -1, dtype=torch.int32)
    if c.kind == "edge":
        table[:, :pages] = torch.arange(pages - 1, -1, -1)
        ids[0, 0, :5] = torch.tensor(
            [0, 128, c.length - c.qlens[0], c.length - 2, c.length - 1]
        )
        ids[1, 0, :129] = torch.arange(129)
        ids[3, 0, :3] = torch.tensor([0, 127, 128])
        if b > 1:
            lens[1] = 129
    else:
        counts = [c.valid] * t
        if c.kind == "tail":
            lens[0] = 0
            counts = [0, 0, 1, 127, 128, 129, 2048]
        if c.kind == "merge":
            counts = ([1024, 1792, 0, 2048, 1, 0], [1024, 256, 2048, 0, 2047, 0])[rank]
            if rank:
                lens[3] = 0
        row = 0
        for i, n in enumerate(c.qlens):
            for j in range(n):
                limit = lens[i] - n + j + 1
                count = counts[row]
                if count:
                    assert count <= limit
                    stride = 65
                    while math.gcd(stride, limit) != 1:
                        stride += 2
                    ids[row, 0, :count] = (
                        ((torch.arange(count) * stride + row * 113 + 7) % limit)
                        .sort()
                        .values
                    )
                row += 1
    return {
        "query": q[..., :512].contiguous(),
        "query_rope": q[..., 512:].contiguous(),
        "packed_kv": kv,
        "sparse_indices": ids,
        "block_table": table,
        "actual_seq_lengths_query": torch.tensor(c.qlens).cumsum(0, dtype=torch.int32),
        "actual_seq_lengths_kv": torch.tensor(lens, dtype=torch.int32),
        "scale_value": 1 / 16,
    }


def digest(d):
    h = hashlib.sha256()
    for x in d.values():
        if torch.is_tensor(x):
            h.update(x.contiguous().view(torch.uint8).numpy().data)
        else:
            h.update(str(x).encode())
    return h.hexdigest()


def positions(d, mode):
    ends = d["actual_seq_lengths_query"]
    counts = torch.diff(ends, prepend=ends.new_zeros(1))
    batch = torch.repeat_interleave(torch.arange(len(ends)), counts)
    ids = d["sparse_indices"][:, 0].long()
    limit = d["actual_seq_lengths_kv"][batch]
    if mode == 3:
        limit = limit - ends[batch] + torch.arange(len(ids)) + 1
    valid = (ids >= 0) & (ids < limit[:, None])
    assert not (valid[:, 1:] & ~valid[:, :-1]).any()
    return batch, ids, valid


def reference(parts, mode):
    """One FP32 softmax over all selected keys across the supplied shards."""
    q = torch.cat([parts[0]["query"], parts[0]["query_rope"]], -1).float()
    values = []
    maxima = []
    sums = []
    maps = [positions(d, mode) for d in parts]
    for start in range(0, len(q), 8):
        rg = slice(start, start + 8)
        scores = []
        vals = []
        for d, (batch, ids, valid) in zip(parts, maps):
            kv = d["packed_kv"]
            logical = ids[rg].clamp_min(0)
            raw = kv[
                d["block_table"][batch[rg, None], logical // kv.shape[1]].long(),
                logical % kv.shape[1],
                0,
            ]
            x = raw[..., :512].contiguous()
            if x.dtype == torch.uint8:
                x = x.view(torch.float8_e4m3fn)
            scale = raw[..., -16:].contiguous().view(torch.float32)
            v = (
                (x.float().unflatten(-1, (4, 128)) * scale[..., None])
                .flatten(-2)
                .bfloat16()
                .float()
            )
            k = (
                v
                if q.shape[-1] == 512
                else torch.cat(
                    [v, raw[..., 512:-16].contiguous().view(torch.bfloat16).float()], -1
                )
            )
            scores.append(
                (q[rg] @ k.transpose(1, 2) * d["scale_value"]).masked_fill(
                    ~valid[rg, None], -torch.inf
                )
            )
            vals.append(v)
        logits = torch.cat(scores, -1)
        m = logits.amax(-1)
        m.masked_fill_(torch.isneginf(m), 0)
        w = (logits - m[..., None]).exp()
        z = w.sum(-1)
        values.append((w / z.clamp_min(1)[..., None]) @ torch.cat(vals, 1))
        maxima.append(m)
        sums.append(z)
    return torch.cat(values), torch.cat(maxima)[None], torch.cat(sums)[None]


def merge(outputs):
    lse = torch.stack([m[0] + z[0].log() for _, m, z in outputs])
    empty = torch.isneginf(lse).all(0)
    weights = lse.masked_fill(empty[None], 0).softmax(0).masked_fill(empty[None], 0)
    return (weights[..., None] * torch.stack([o.float() for o, _, _ in outputs])).sum(0)
