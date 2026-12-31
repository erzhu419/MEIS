"""Batch-one serving for Wave 3. All archive offsets are physical and half-open.

The reader is the frozen SparseQwenEngine. Routing and scoring are deliberately
outside the reader. No question cache is ever written back into a prefix.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from math import ceil, floor
import random
import resource
from statistics import fmean
import sys
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import Tensor
import torch.nn.functional as F

from hegelkv.sota_bench import datasets
from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine, _causal_prefill, _group_matmul
from hegelkv.v4.track2_recompress import rotate_keys_delta
from hegelkv.v4.w3.contracts import Layout, assert_finite_json, gap_positions, safe_gap_cap


class UnsupportedPosition(ValueError):
    """Requested coordinates, including reserved online tokens, exceed the reader."""


def tensor_bytes(obj: Any) -> int:
    """Unique backing storage bytes, including tensor posting lists and views."""
    seen = set()

    def count(x):
        if isinstance(x, Tensor):
            storage = x.untyped_storage()
            key = (x.device, storage.data_ptr())
            if key in seen:
                return 0
            seen.add(key)
            return storage.nbytes()
        if is_dataclass(x):
            return sum(count(getattr(x, f.name)) for f in fields(x))
        if isinstance(x, Mapping):
            return sum(count(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return sum(count(v) for v in x)
        return 0

    return count(obj)


def coalesce_spans(page_ids: Sequence[int]) -> list[tuple[int, int]]:
    """Sort and merge distinct consecutive IDs into half-open runs."""
    spans = []
    for p in sorted(set(page_ids)):
        if p < 0:
            raise ValueError("negative page ID")
        if spans and spans[-1][1] == p:
            spans[-1] = spans[-1][0], p + 1
        else:
            spans.append((p, p + 1))
    return spans


def _limit(engine):
    return min(32768, int(engine.model.config.max_position_embeddings))


def _check_limit(layout, n_online, limit):
    end = max(layout.query_start_read_pos + n_online,
              layout.write_positions[-1] + 1 if layout.write_positions else 0)
    if end > min(limit, layout.accepted_context_limit):
        raise UnsupportedPosition(f"{end} positions required, limit {limit}")


class RawArchiveStore:
    """Host int32 archive. Only visible IDs may enter an index or reconstruction."""

    def __init__(self, token_ids, *, visible_spans=None, prefix_version="v0", page_size=64,
                 summary_index=None, authorized_state=None):
        ids = torch.as_tensor(token_ids, device="cpu")
        if ids.ndim != 1 or page_size <= 0 or (ids.is_floating_point() and ids.numel()):
            raise ValueError("expected 1D integer IDs and a positive page size")
        if ids.numel() and (ids.min() < 0 or ids.max() > torch.iinfo(torch.int32).max):
            raise ValueError("token ID outside nonnegative int32")
        self.token_ids = ids.to(torch.int32, copy=True).contiguous()
        self.page_size = page_size
        spans = visible_spans if visible_spans is not None else ([(0, len(ids))] if len(ids) else [])
        self.visible_spans = tuple((lo, hi) for lo, hi in spans)
        prev = 0
        for lo, hi in self.visible_spans:
            if not prev <= lo < hi <= len(ids):
                raise ValueError("visible spans must be ordered, disjoint and within the prefix")
            prev = hi
        self.prefix_version = prefix_version
        self.summary_index = summary_index
        self.authorized_state = authorized_state
        self.workspace_bytes = 0

    def invalidate(self, prefix_version):
        if self.prefix_version == prefix_version:
            raise ValueError("invalidation requires a fresh prefix version")
        self.prefix_version = prefix_version
        self.summary_index = self.authorized_state = None
        self.workspace_bytes = 0

    @property
    def token_id_bytes(self):
        return self.token_ids.nbytes

    @property
    def index_bytes(self):
        if hasattr(self.summary_index, "index_bytes"):
            return self.summary_index.index_bytes
        return tensor_bytes(self.summary_index)

    def byte_counts(self):
        return dict(token_id_bytes=self.token_id_bytes, index_bytes=self.index_bytes,
                    posting_bytes=getattr(self.summary_index, "posting_bytes", 0),
                    authorized_state_bytes=tensor_bytes(self.authorized_state),
                    workspace_bytes=self.workspace_bytes)

    def public_ids(self):
        """Keep page addresses aligned while withholding every invisible token."""
        if self.visible_spans == ((0, len(self.token_ids)),):
            return self.token_ids.tolist()
        public = torch.zeros_like(self.token_ids)
        for lo, hi in self.visible_spans:
            public[lo:hi] = self.token_ids[lo:hi]
        return public.tolist()

    def build_index(self, scout):
        self.summary_index = scout.build_index(self.public_ids(), page_size=self.page_size)
        return self.summary_index

    def _indices(self, spans):
        return tuple(i for start, end in spans for lo, hi in self.visible_spans
                     for i in range(max(start, lo), min(end, hi)))

    def _pack(self, indices, name, write, read, q_write, q_read, limit, n_online):
        if q_read + n_online > limit or q_write > limit or (write and write[-1] >= limit):
            raise UnsupportedPosition(f"{name} exceeds {limit} positions with {n_online} reserved")
        index = torch.tensor(indices, dtype=torch.long)
        selected = self.token_ids.index_select(0, index)
        # Explicit gather scratch only. Model activations are in the sampled peak.
        self.workspace_bytes = index.nbytes + selected.nbytes
        return Layout(name, indices, tuple(selected.tolist()), tuple(write), tuple(read), q_read,
                      limit, prefix_version=self.prefix_version, query_start_write_pos=q_write)

    def build_layout(self, pages, *, name="Gsafe", n_online, max_pos=32768,
                     sink_tokens=64, local_window=512):
        """Materialize a disjoint sink, remote, page-aligned tail union exactly once."""
        if name not in ("Gsafe", "C", "D", "X", "A", "B_static"):
            raise ValueError(f"unknown serving layout {name}")
        if min(sink_tokens, local_window, n_online) < 0:
            raise ValueError("negative reservation")
        limit = min(max_pos, 32768)
        n, p = len(self.token_ids), self.page_size
        spans = [(0, min(sink_tokens, n)), (max(0, n - local_window) // p * p, n)]
        for lo, hi in coalesce_spans(pages):
            if (hi - 1) * p >= n:
                raise ValueError("page outside archive")
            spans.append((lo * p, min(hi * p, n)))
        merged = []
        for lo, hi in sorted(spans):
            if merged and lo <= merged[-1][1]:
                merged[-1] = merged[-1][0], max(merged[-1][1], hi)
            else:
                merged.append((lo, hi))
        indices = self._indices(merged)
        if len(indices) + n_online > limit:
            raise UnsupportedPosition("survivors plus online reservation exceed reader limit")
        if name == "Gsafe":
            gaps = sum(b > a + 1 for a, b in zip((-1, *indices), (*indices, n)))
            cap = safe_gap_cap(len(indices), n_online, gaps, max_pos=limit)
            write, q_write = gap_positions(indices, n, cap)
        elif name == "D":
            write, q_write = range(len(indices)), len(indices)
        else:
            write, q_write = indices, n
        read, q_read = (range(len(indices)), len(indices)) if name in ("X", "B_static") else (write, q_write)
        return self._pack(indices, name, write, read, q_write, q_read, limit, n_online)

    def refill(self, engine, pages, *, n_online, name="Gsafe", decode_backend="sdpa"):
        if name not in ("Gsafe", "C", "D", "X"):
            raise ValueError("raw refill requires a rebuilt layout")
        layout = _selection(engine, self, pages, n_online, name)
        return PackedReader(engine, layout, _refill(engine, layout), decode_backend, self)


def _selection(engine, archive, pages, n_online, name):
    if archive.page_size != engine.page_size:
        raise ValueError("archive/reader page size mismatch")
    return archive.build_layout(pages, name=name, n_online=n_online, max_pos=_limit(engine),
                                sink_tokens=engine.sink_pages * engine.page_size,
                                local_window=engine.local_window)


def _rephase(engine, k, old, new):
    if old == new:
        return k
    delta = torch.tensor([b - a for a, b in zip(old, new, strict=True)], device=k.device)
    return rotate_keys_delta(k, delta, engine.model.model.rotary_emb.inv_freq)


class WarmHybridKVStore:
    """Pinned layer slabs with a bounded, frame-specific device LRU per layer.

    At b=0 we cache context-independent, pre-RoPE first-layer projections and
    perform exact causal reconstruction. At b>0 we also retain H_b and lower
    KV from bounded causal segments. The latter is approximate suffix replay.
    """

    def __init__(self, model_id, *, device="cpu", layer_boundary=1, capacity_pages=64):
        if capacity_pages < 1 or layer_boundary < 0:
            raise ValueError("invalid warm cache dimensions")
        self.model_id, self.device = model_id, torch.device(device)
        self.layer_boundary, self.capacity_pages = layer_boundary, capacity_pages
        self.host, self.cache, self.tables = {}, {}, {}
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.h2d_bytes = self.cache_hits = self.cache_misses = 0
        self.archive = None

    @property
    def miss_rate(self):
        return self.cache_misses / max(1, self.cache_hits + self.cache_misses)

    def stats(self):
        return dict(cache_hits=self.cache_hits, cache_misses=self.cache_misses,
                    miss_rate=self.miss_rate, h2d_bytes=self.h2d_bytes,
                    host_kv_bytes=tensor_bytes(self.host), device_cache_bytes=tensor_bytes(self.cache))

    def load_layer(self, layer_idx, pages):
        """Copy a page-major tensor, preserving arbitrary per-page dimensions."""
        if self.stream:
            self.stream.synchronize()
        host = torch.empty(pages.shape, dtype=pages.dtype, device="cpu", pin_memory=bool(self.stream))
        host.copy_(pages)
        self.host[layer_idx] = host
        self.tables[layer_idx] = OrderedDict()
        self.cache.pop(layer_idx, None)

    def gather(self, layout, layer_idx, page_ids):
        """One DMA per contiguous miss run. Duplicate requests share one lookup."""
        host = self.host[layer_idx]
        ids = list(map(int, page_ids))
        unique = sorted(set(ids))
        if len(unique) > self.capacity_pages or any(p < 0 or p >= len(host) for p in unique):
            raise ValueError("page set exceeds cache capacity or host bounds")
        key = layout.cache_key(self.model_id, self.layer_boundary)
        table = self.tables[layer_idx]
        if layer_idx not in self.cache:
            self.cache[layer_idx] = torch.empty((min(len(host), self.capacity_pages), *host.shape[1:]),
                                                dtype=host.dtype, device=self.device)
        cache = self.cache[layer_idx]
        misses = []
        for page in unique:
            if (key, page) in table:
                table.move_to_end((key, page))
            else:
                misses.append(page)
        self.cache_hits += len(unique) - len(misses)
        self.cache_misses += len(misses)
        for page in misses:
            if len(table) == len(cache):
                _, slot = table.popitem(last=False)
            else:
                slot = len(table)
            table[key, page] = slot
        def slots(pages):
            return torch.tensor([table[key, p] for p in pages], dtype=torch.long).to(
                self.device, non_blocking=True)

        for lo, hi in coalesce_spans(misses):
            block = host[lo:hi]
            if self.stream:
                self.h2d_bytes += block.nbytes
            start = table[key, lo]
            if all(table[key, p] == start + p - lo for p in range(lo, hi)):
                cache[start:start + hi - lo].copy_(block, non_blocking=True)
            else:
                cache.index_copy_(0, slots(range(lo, hi)), block.to(self.device, non_blocking=True))
        order = slots(ids)
        return cache.index_select(0, order).contiguous()

    @torch.inference_mode()
    def ingest(self, engine, archive, *, segment_size=4096):
        from hegelkv.v4.track2_triton_offload import _check_host_capacity

        decoder = engine.model.model
        p, b = archive.page_size, self.layer_boundary
        segment_size = min(segment_size, _limit(engine)) // p * p
        if not segment_size or b > len(decoder.layers) or p != engine.page_size:
            raise ValueError("invalid segment size, page size or layer boundary")
        self.archive = None
        self.host.clear()
        self.cache.clear()
        self.tables.clear()
        self.segment_size = segment_size
        weight = decoder.embed_tokens.weight
        pages = ceil(len(archive.token_ids) / p)
        shapes = {i: (pages, p, 2, engine.kv_heads, decoder.layers[i].self_attn.head_dim)
                  for i in range(max(1, b))}
        if b:
            shapes[b] = (pages, p, weight.size(1))
        _check_host_capacity(sum(torch.Size(shape).numel() * weight.element_size()
                                 for shape in shapes.values()))
        for i, shape in shapes.items():
            self.host[i] = torch.zeros(shape, dtype=weight.dtype, pin_memory=bool(self.stream))
            self.tables[i] = OrderedDict()
        for start in range(0, len(archive.token_ids), segment_size):
            indices = archive._indices([(start, start + segment_size)])
            if not indices:
                continue
            index = torch.tensor(indices)
            ids, pos = engine._inputs(archive.token_ids[index], index - start)
            hidden = decoder.embed_tokens(ids)
            rope = decoder.rotary_emb(hidden, pos) if b else None
            for i in range(max(1, b)):
                layer = decoder.layers[i]
                if b:
                    q, k, v = engine._project(layer, hidden, rope)
                    hidden = engine._finish(layer, hidden, _causal_prefill(q, k, v))
                else:
                    attn = layer.self_attn
                    x = layer.input_layernorm(hidden)
                    shape = (1, len(indices), engine.kv_heads, attn.head_dim)
                    k = attn.k_proj(x).view(shape)
                    if getattr(attn, "k_norm", None) is not None:
                        k = attn.k_norm(k)
                    k, v = k.transpose(1, 2), attn.v_proj(x).view(shape).transpose(1, 2)
                slab = torch.stack((k[0], v[0]), dim=0).permute(2, 0, 1, 3)
                self.host[i].flatten(0, 1).index_copy_(0, index, slab.cpu())
            if b:
                self.host[b].flatten(0, 1).index_copy_(0, index, hidden[0].cpu())
        self.archive, self.version, self.engine = archive, archive.prefix_version, engine

    def _layers(self, layout):
        """Prefetch layer i+1 while compute consumes i. Transfer only selected pages."""
        p = self.archive.page_size
        indices = layout.physical_token_indices
        pages = sorted({j // p for j in indices})
        offsets = {page: i * p for i, page in enumerate(pages)}
        rows = torch.tensor([offsets[j // p] + j % p for j in indices],
                            device=self.device, dtype=torch.long)
        compute = torch.cuda.current_stream(self.device) if self.stream else None

        def fetch(i):
            if not self.stream:
                return self.gather(layout, i, pages)
            with torch.cuda.stream(self.stream):
                return self.gather(layout, i, pages)

        block = fetch(0)
        for i in range(self.layer_boundary + 1):
            if self.stream:
                compute.wait_stream(self.stream)
                block.record_stream(compute)
            next_block = fetch(i + 1) if i < self.layer_boundary else None
            yield block.flatten(0, 1).index_select(0, rows)
            block = next_block

    def refill(self, engine, pages, *, n_online, name="Gsafe", decode_backend="sdpa"):
        if self.archive is None or self.version != self.archive.prefix_version or engine is not self.engine:
            raise ValueError("stale or missing warm archive, ingest the current version")
        if name not in ("Gsafe", "C", "D", "X"):
            raise ValueError("invalid warm layout")
        layout = _selection(engine, self.archive, pages, n_online, name)
        return PackedReader(engine, layout, _refill(engine, layout, self), decode_backend, self.archive)


@torch.inference_mode()
def _refill(engine, layout, warm=None):
    decoder = engine.model.model
    b = warm.layer_boundary if warm else 0
    kv = []
    if warm:
        blocks = warm._layers(layout)
    if b:
        old = tuple(i % warm.segment_size for i in layout.physical_token_indices)
        for _ in range(b):
            k, v = next(blocks).permute(1, 2, 0, 3).unbind()
            kv.append((_rephase(engine, k[None], old, layout.read_positions), v[None]))
        hidden = next(blocks)[None]
        pos = torch.tensor(layout.write_positions, device=engine.device, dtype=torch.long)[None]
    else:
        ids, pos = engine._inputs(layout.packed_token_ids, layout.write_positions)
        hidden = decoder.embed_tokens(ids)
    rope = decoder.rotary_emb(hidden, pos)
    for i in range(b, len(decoder.layers)):
        layer = decoder.layers[i]
        if warm and i == 0:
            k, v = next(blocks).permute(1, 2, 0, 3).unbind()
            attn = layer.self_attn
            q = attn.q_proj(layer.input_layernorm(hidden)).view(1, len(layout.packed_token_ids),
                                                                engine.heads, attn.head_dim)
            if getattr(attn, "q_norm", None) is not None:
                q = attn.q_norm(q)
            q, k = engine._apply_rope(q.transpose(1, 2), k[None], *rope)
            v = v[None]
        else:
            q, k, v = engine._project(layer, hidden, rope)
        if i + 1 < len(decoder.layers):
            hidden = engine._finish(layer, hidden, _causal_prefill(q, k, v))
        kv.append((_rephase(engine, k, layout.write_positions, layout.read_positions), v))
    return kv


class _PackedOnline:
    """Private decode buffers compatible with SparseQwenEngine._forward."""
    q_content_span = None

    def __init__(self, reader, reserve):
        self.kv, self.end = [], []
        self.paged = reader.decode_backend == "triton"
        self.prefix = len(reader.layout.packed_token_ids)
        self.p = reader.engine.page_size
        if self.paged:
            self.slots = torch.arange(self.prefix // self.p, device=reader.engine.device,
                                      dtype=torch.int32)
        for pair in reader.kv:
            buffers = []
            for t in pair:
                buf = t.new_empty((1, t.size(1), self.prefix + reserve, t.size(-1)))
                buf[:, :, :self.prefix].copy_(t)
                buffers.append(buf)
            self.kv.append(buffers)
            self.end.append(self.prefix)

    def attend(self, i, q, k, v):
        first, n = self.end[i], q.size(2)
        end = self.end[i] = first + n
        for buf, t in zip(self.kv[i], (k, v)):
            buf[:, :, first:end].copy_(t)
        k, v = (buf[:, :, :end] for buf in self.kv[i])
        if self.paged and first > self.prefix and n == 1:
            from hegelkv.v4.track2_triton_offload import triton_paged_gqa_decode

            m = len(self.slots) * self.p
            # Partial page and all online KV stay in the unpadded fixed segment.
            remote = [t[0, :, :m].unflatten(1, (len(self.slots), self.p)) for t in (k, v)]
            return triton_paged_gqa_decode(q, k[0, :, m:], v[0, :, m:], *remote, self.slots)
        mask = None
        if n > 1:
            mask = torch.ones(n, end, device=q.device, dtype=torch.bool).tril_(first)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))


@dataclass
class PackedReader:
    engine: SparseQwenEngine
    layout: Layout
    kv: Sequence[tuple[Tensor, Tensor]]
    decode_backend: str = "sdpa"
    source: RawArchiveStore | None = None

    @torch.inference_mode()
    def decode(self, question_ids, *, max_new_tokens, on_token=None, stop_token_ids=()):
        if self.source is not None and self.source.prefix_version != self.layout.prefix_version:
            raise ValueError("stale reader for an invalidated archive")
        if self.decode_backend not in ("sdpa", "triton"):
            raise ValueError("choose sdpa or triton")
        if self.decode_backend == "triton" and self.engine.device.type != "cuda":
            raise ValueError("Triton decode requires CUDA")
        if not len(question_ids) or max_new_tokens < 1:
            raise ValueError("empty question or generation")
        reserve = len(question_ids) + max_new_tokens
        _check_limit(self.layout, reserve, _limit(self.engine))
        run = _PackedOnline(self, reserve)
        ids, pos = self.engine._inputs(question_ids, None, self.layout.query_start_read_pos)
        tokens, reason = [], "length"
        for _ in range(max_new_tokens):
            logits = self.engine._forward(run, ids, pos, last_only=True)
            ids = logits.argmax(dim=-1).masked_fill(~logits.isfinite().all(dim=-1), -1)
            tokens.append(ids.item())
            if tokens[-1] < 0:
                raise ValueError("non-finite reader logits")
            if on_token is not None:
                on_token()
            if tokens[-1] in stop_token_ids:
                reason = "eos"
                break
            pos = pos[:, -1:] + 1
        return dict(token_ids=tokens, stop_reason=reason)


def native_full_kv(engine, archive, *, n_online):
    """Use every allowed token in the original frame. Never crop to fit."""
    n = len(archive.token_ids)
    if n + n_online > _limit(engine):
        raise UnsupportedPosition(f"native prefix {n} + {n_online} exceeds {_limit(engine)}")
    layout = archive.build_layout([], name="C", n_online=n_online, max_pos=_limit(engine),
                                  sink_tokens=n, local_window=0)
    return PackedReader(engine, layout, _refill(engine, layout), source=archive)


def retrieved_text_contiguous_prefill(engine, archive, pages, *, n_online):
    """Concatenate original token slices and use ordinary contiguous causal attention."""
    return archive.refill(engine, pages, n_online=n_online, name="D")


@torch.inference_mode()
def b_static_packed(engine, archive, pages, *, n_online, donor=None):
    """Select contextualized original KV and rotate each KV head just once."""
    if donor is None:
        donor = native_full_kv(engine, archive, n_online=0)
    if (donor.source is not archive or donor.layout.prefix_version != archive.prefix_version
            or donor.engine is not engine or donor.layout.layout_name != "C"
            or len(donor.layout.packed_token_ids) != sum(hi - lo for lo, hi in archive.visible_spans)):
        raise ValueError("stale or incomplete B-static donor")
    layout = _selection(engine, archive, pages, n_online, "B_static")
    lookup = {p: i for i, p in enumerate(donor.layout.physical_token_indices)}
    indices = torch.tensor([lookup[p] for p in layout.physical_token_indices],
                           device=engine.device, dtype=torch.long)
    kv = [(_rephase(engine, k.index_select(2, indices), layout.write_positions, layout.read_positions),
           v.index_select(2, indices)) for k, v in donor.kv]
    return PackedReader(engine, layout, kv, source=archive)


@torch.inference_mode()
def sink_heavy_hitter_eviction(engine, archive, *, budget, sink_tokens, n_online, chunk_size=64):
    """Stream visible chunks, retaining sink and highest cumulative attention mass.

    Scores sum real causal attention over layers, heads and queries. After each
    eviction retained tokens are compacted in order and their keys rephased.
    """
    if not 0 <= sink_tokens <= budget or min(budget, chunk_size) < 1:
        raise ValueError("invalid sink or cache budget")
    limit = _limit(engine)
    if budget + n_online > limit:
        raise UnsupportedPosition("streaming cache plus reservation exceeds reader")
    chunk_size = min(chunk_size, limit - budget)
    if not chunk_size:
        raise UnsupportedPosition("no space for a streaming chunk")
    decoder = engine.model.model
    kv, physical = [], []
    scores = torch.empty(0, device=engine.device)
    for lo, hi in archive.visible_spans:
        for start in range(lo, hi, chunk_size):
            end = min(start + chunk_size, hi)
            before, size = len(physical), end - start
            physical.extend(range(start, end))
            scores = F.pad(scores, (0, size))
            ids, pos = engine._inputs(archive.token_ids[start:end], None, before)
            hidden = decoder.embed_tokens(ids)
            rope = decoder.rotary_emb(hidden, pos)
            future = torch.ones(size, len(physical), device=engine.device, dtype=torch.bool).triu_(before + 1)
            fresh = []
            for i, layer in enumerate(decoder.layers):
                q, k, v = engine._project(layer, hidden, rope)
                if kv:
                    k, v = (torch.cat((old, new), dim=2) for old, new in zip(kv[i], (k, v)))
                logits = _group_matmul(q.float(), k.float().mT) * q.size(-1) ** -0.5
                weights = logits.masked_fill_(future, -torch.inf).softmax(-1)
                scores += weights.sum((0, 1, 2))
                if i + 1 < len(decoder.layers):
                    attended = _group_matmul(weights, v.float()).to(q.dtype)
                    hidden = engine._finish(layer, hidden, attended)
                fresh.append((k, v))
            kv = fresh
            if len(physical) > budget:
                rank = scores[sink_tokens:].argsort(descending=True, stable=True)
                keep = torch.cat((torch.arange(sink_tokens, device=engine.device),
                                  rank[:budget - sink_tokens].sort().values + sink_tokens))
                delta = torch.arange(budget, device=engine.device) - keep
                kv = [(rotate_keys_delta(k.index_select(2, keep), delta, decoder.rotary_emb.inv_freq),
                       v.index_select(2, keep)) for k, v in kv]
                scores = scores[keep]
                physical = [physical[j] for j in keep.tolist()]
    n = len(physical)
    layout = archive._pack(tuple(physical), "D", range(n), range(n), n, n, limit, n_online)
    return PackedReader(engine, layout, kv if kv else _refill(engine, layout), source=archive)


def retention_recall(physical_indices, gold_pages, *, prefix_len, page_size=64, answer_positions=()):
    """Join physical survivors with evaluator-only annotations after inference.

    A full page includes every original token, including on a short final page.
    Missing annotations give undefined recall.
    """
    if prefix_len < 0 or page_size <= 0:
        raise ValueError("invalid prefix length or page size")
    survivors = set(physical_indices)
    pages = set(gold_pages)
    answers = set(answer_positions) if answer_positions is not None else set()
    touched = full = 0
    for page in pages:
        start = page * page_size
        if not 0 <= start < prefix_len:
            raise ValueError("gold page outside prefix")
        positions = range(start, min(start + page_size, prefix_len))
        retained = sum(i in survivors for i in positions)
        touched += retained > 0
        full += retained == len(positions)
    return dict(touched_page_recall=touched / len(pages) if pages else None,
                full_page_recall=full / len(pages) if pages else None,
                answer_token_recall=len(answers & survivors) / len(answers) if answers else None)


@dataclass
class KUPack:
    items: list[datasets.LongMemEvalItem]
    skipped_question_ids: list[str]
    lost_evidence_question_ids: list[str]


def _history_prefix(row, tokenizer, header, max_tokens):
    """The complete packing decision. Read only timestamps, roles and text."""
    dates, sessions = row["haystack_dates"], row["haystack_sessions"]
    if len(dates) != len(sessions):
        raise ValueError("unaligned session dates")
    order = sorted(range(len(dates)), key=dates.__getitem__)
    prefix, offsets = list(header), {}
    for i in order:
        if len(prefix) >= max_tokens:
            break
        text = f"[Session {dates[i]}]\n"
        text += "".join(f"{m['role'].capitalize()}: {m['content']}\n" for m in sessions[i]) + "\n"
        ids = datasets._encode(tokenizer, text)
        offsets[i] = len(prefix), len(prefix) + len(ids)
        prefix.extend(ids[:max_tokens - len(prefix)])
    return prefix, order, offsets


def pack_ku_chronological_blind(rows, tokenizer, max_tokens, *, prompt_mode="chat",
                                page_size=64, local_window=512):
    """Pack oldest-first up to a prefix-only cap. Audit annotations after packing."""
    if prompt_mode not in ("raw", "chat") or max_tokens < 0:
        raise ValueError("invalid prompt mode or token cap")
    chat = prompt_mode == "chat"
    header = datasets._encode(tokenizer, datasets._HISTORY_CHAT if chat else datasets._HISTORY)
    result = KUPack([], [], [])
    for row in rows:
        if row.get("question_type", "knowledge-update") != "knowledge-update":
            continue
        qid = str(row["question_id"])
        prefix, order, offsets = _history_prefix(row, tokenizer, header, max_tokens)
        if len(prefix) <= len(header):
            result.skipped_question_ids.append(qid)
            continue
        question = (f"\nQuestion (as of {row['question_date']}): {row['question']}\n"
                    "Provide only the concise, most up-to-date answer.")
        question += "<|im_end|>\n<|im_start|>assistant\n" if chat else "\nAnswer:"
        query = datasets._encode(tokenizer, question)

        # Evaluator only. Never move the cut, remove a question or fill a gap based on evidence.
        answers = set(row.get("answer_session_ids") or ())
        sids = row.get("haystack_session_ids", list(range(len(order))))
        evidence = [i for i in order if sids[i] in answers or
                    any(m.get("has_answer") for m in row["haystack_sessions"][i])]
        lost = bool(answers.difference(sids))
        spans, latest, earlier = [], [], []
        for i in evidence:
            if i not in offsets:
                lost = True
                continue
            start, stop = offsets[i]
            _, turns = datasets._session(tokenizer, row["haystack_dates"][i], row["haystack_sessions"][i])
            marked = [(start + a, start + b) for a, b in turns] or [(start, stop)]
            retained = [(a, b) for a, b in marked if b <= len(prefix)]
            lost |= len(retained) != len(marked)
            spans.extend(retained)
            (latest if i == evidence[-1] else earlier).extend(retained)
        if lost:
            result.lost_evidence_question_ids.append(qid)
        pages = datasets._pages(latest, page_size)
        local = any((p + 1) * page_size > len(prefix) - local_window for p in pages)
        result.items.append(datasets.LongMemEvalItem(
            qid, prefix, query, str(row.get("answer", "")), spans, pages,
            datasets._pages(earlier, page_size) - pages, local,
        ))
    return result


def amortize_queries(ingest_ms, query_ms, queries=(1, 8, 32)):
    """Mean cost per request when one archive ingestion serves Q questions."""
    if any(q <= 0 for q in queries):
        raise ValueError("query counts must be positive")
    return {q: ingest_ms / q + query_ms for q in queries}


def _percentile(samples, fraction):
    values = sorted(samples)
    i = (len(values) - 1) * fraction
    return values[floor(i)] + (i % 1) * (values[ceil(i)] - values[floor(i)])


def failure_status(error):
    if isinstance(error, UnsupportedPosition):
        return "unsupported_pos_limit"
    if isinstance(error, (MemoryError, torch.OutOfMemoryError)) or "out of memory" in str(error).lower():
        return "OOM"
    return "error"


def process_peak_cpu_mb():
    """Process-wide ru_maxrss high-water mark in MiB, shared across trials and arms."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


def _measure(ingest, device):
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        stream = torch.cuda.current_stream(device)
    wall, events = [], []

    def mark():
        if cuda:
            event = torch.cuda.Event(enable_timing=True)
            event.record(stream)
            events.append(event)
        wall.append(perf_counter())

    mark()
    query = ingest()
    if cuda:
        torch.cuda.synchronize(device)
    mark()
    result = query(mark)
    if cuda:
        torch.cuda.synchronize(device)
    if len(wall) != 34 or len(result["token_ids"]) != 32:
        raise ValueError("timing requires 32 real tokens and one callback per token")

    def metrics(elapsed):
        return dict(ingest_ms=elapsed(0, 1), cold_ttft_ms=elapsed(0, 2), warm_ttft_ms=elapsed(1, 2),
                    itl_ms=elapsed(2, 33) / 31, total_8tok_ms=elapsed(1, 9),
                    total_32tok_ms=elapsed(1, 33), cold_total_8tok_ms=elapsed(0, 9),
                    cold_total_32tok_ms=elapsed(0, 33))

    timings = metrics(lambda a, b: (wall[b] - wall[a]) * 1000)
    if cuda:
        timings.update({"cuda_" + k: v for k, v in metrics(
            lambda a, b: events[a].elapsed_time(events[b])).items()})
    peak_cpu = process_peak_cpu_mb()
    return dict(**result, timings_ms=timings, process_peak_cpu_mb=peak_cpu, peak_cpu_mb=peak_cpu,
                peak_vram_mb=torch.cuda.max_memory_allocated(device) / 2**20 if cuda else 0.0)


def benchmark_serving_request(arms: Mapping[str, Callable], *, device="cpu", warmup=5,
                              repetitions=3, seed=401):
    """Randomized paired trials. Each factory ingests host inputs and returns query(on_token).

    Measure from ingestion and from the first query against that same prepared
    archive. No route or pages are pre-warmed with the timed question. The 8-token
    milestone is observed in the same uninterrupted 32-token greedy generation.
    """
    if warmup < 0 or repetitions < 1 or not arms:
        raise ValueError("expected nonempty arms, nonnegative warmup and positive repetitions")
    rng, device = random.Random(seed), torch.device(device)
    samples = {name: [] for name in arms}
    errors = {name: [] for name in arms}
    for trial in range(-warmup, repetitions):
        order = list(arms)
        rng.shuffle(order)
        for position, name in enumerate(order):
            try:
                sample = _measure(arms[name], device)
                if trial >= 0:
                    samples[name].append(dict(**sample, trial=trial, order=position))
                del sample
            except (RuntimeError, MemoryError, ValueError) as exc:
                status = failure_status(exc)
                errors[name].append(dict(status=status, error=str(exc), trial=trial, order=position))
                if status == "OOM" and device.type == "cuda":
                    torch.cuda.empty_cache()
    results = {}
    for name, rows in samples.items():
        failed = errors[name]
        summary = dict(status=failed[0]["status"] if failed else "ok", failures=failed,
                       samples=rows, timings_ms={}, p50={}, p95={})
        if rows:
            for key in rows[0]["timings_ms"]:
                times = [r["timings_ms"][key] for r in rows]
                summary["timings_ms"][key] = fmean(times)
                summary["p50"][key] = _percentile(times, .5)
                summary["p95"][key] = _percentile(times, .95)
            times = summary["timings_ms"]
            summary["amortized_ms"] = amortize_queries(times["ingest_ms"], times["total_32tok_ms"])
        results[name] = summary
    assert_finite_json(results)
    return results
