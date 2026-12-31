"""Request-level timing and the frozen local-block adaptation for Wave 4."""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
from statistics import fmean
from time import perf_counter
from typing import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine, _causal_prefill
from hegelkv.v4.w3.contracts import Route
from hegelkv.v4.w3.runtime import _percentile, process_peak_cpu_mb, tensor_bytes
from hegelkv.v4.w3.scout import _route, _shortlist
from hegelkv.v4.w3.vote import eligible_page_mask


def pooled_percentiles(values: Sequence[float]) -> dict[str, float | int | bool | None]:
    """Pool individual request measurements, suppressing p95 on small panels."""
    samples = list(map(float, values))
    if not samples or not all(map(math.isfinite, samples)):
        raise ValueError("expected a nonempty sequence of finite samples")
    suppress = len(samples) < 16
    return {
        "p50": _percentile(samples, .5),
        "p95": None if suppress else _percentile(samples, .95),
        "p95_suppressed": suppress,
        "mean": fmean(samples),
        "min": min(samples),
        "max": max(samples),
        "n": len(samples),
    }


def amortized_latency_ms(ingest_ms: float, per_query_ms_list: Sequence[float],
                         q_values: Sequence[int] = (1, 8, 32)) -> dict[str, float]:
    """Charge one archive ingest and the first Q actual queries from that archive."""
    times = list(map(float, per_query_ms_list))
    if not all(math.isfinite(t) and t >= 0 for t in [ingest_ms, *times]):
        raise ValueError("latencies must be finite and nonnegative")
    if any(type(q) is not int or not 1 <= q <= len(times) for q in q_values):
        raise ValueError("each Q requires Q observed query times from the same archive")
    return {str(q): (ingest_ms + math.fsum(times[:q])) / q for q in q_values}


def sample_host_ram_bytes() -> int:
    """Read the process peak resident set, falling back to its current RSS."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            sizes = {line.split()[0]: int(line.split()[1]) * 1024 for line in status
                     if line.startswith(("VmHWM:", "VmRSS:"))}
        if sizes:
            return sizes.get("VmHWM:", sizes.get("VmRSS:", 0))
    except OSError:
        pass
    return int(process_peak_cpu_mb() * 2**20)


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _digest(decoder, depth: int, segment_size: int) -> str:
    """Hash only the frozen encoder, in bounded host chunks, once at setup."""
    digest = hashlib.sha256(f"local_block_layer2_adapt:{depth}:{segment_size}".encode())
    modules = [decoder.embed_tokens, *decoder.layers[:depth]]
    if hasattr(decoder, "rotary_emb"):
        modules.append(decoder.rotary_emb)
    for i, module in enumerate(modules):
        for name, t in (*module.named_parameters(), *module.named_buffers()):
            digest.update(f"{i}:{name}:{t.dtype}:{tuple(t.shape)}".encode())
            for chunk in t.detach().flatten().split(1 << 22):
                digest.update(chunk.contiguous().view(torch.uint8).cpu().numpy())
    return digest.hexdigest()


def _visible_ranges(n, visible_spans, excluded_spans):
    if visible_spans is not None and excluded_spans is not None:
        raise ValueError("provide only one of visible_spans and excluded_spans")
    spans = visible_spans if visible_spans is not None else excluded_spans
    previous = 0
    for lo, hi in (() if spans is None else spans):
        if not previous <= lo < hi <= n:
            raise ValueError("expected ordered disjoint half-open spans within the prefix")
        if visible_spans is not None:
            yield lo, hi
        elif previous < lo:
            yield previous, lo
        previous = hi
    if visible_spans is None and previous < n:
        yield previous, n


@dataclass(frozen=True)
class LocalBlockIndex:
    page_vectors: Tensor
    valid_pages: Tensor
    ingest_ms: float
    encoder_digest: str

    @property
    def index_bytes(self) -> int:
        return tensor_bytes((self.page_vectors, self.valid_pages))


class LocalBlockRepresentativeRouter:
    """Local-block adaptation using layer-two causal states and physical 64-token pages.

    Each group of four consecutive page means represents one 256-token block.
    The caller supplies public retrieval IDs, including any R6 masking, and
    eligibility separately so the same index can serve many questions.
    """

    selector_name = "local_block_layer2_adapt"

    def __init__(self, model, *, layer_idx: int = 2, segment_size: int = 4096,
                 encoder_digest: str | None = None):
        if hasattr(model, "model") and hasattr(model.model, "rotary_emb"):
            model = SparseQwenEngine(model)
        self.engine = model if isinstance(model, SparseQwenEngine) else None
        # Plain embedding + layer stacks also support small CPU test encoders.
        self.decoder = self.engine.model.model if self.engine else getattr(model, "model", model)
        if not 1 <= layer_idx <= len(self.decoder.layers) or not 1 <= segment_size <= 4096:
            raise ValueError("invalid one-based layer depth or local segment size")
        self.decoder.eval()
        self.device = self.decoder.embed_tokens.weight.device
        self.layer_idx = layer_idx
        self.segment_size = segment_size
        self.encoder_digest = encoder_digest or _digest(self.decoder, layer_idx, segment_size)
        self.ingest_ms = self.route_ms = 0.0
        self.index_bytes = 0

    def _encode(self, ids):
        tokens = torch.as_tensor(ids, dtype=torch.long, device=self.device).view(1, -1)
        hidden = self.decoder.embed_tokens(tokens)
        if self.engine:
            pos = torch.arange(tokens.size(1), device=self.device)[None]
            rope = self.decoder.rotary_emb(hidden, pos)
        for i in range(self.layer_idx):
            layer = self.decoder.layers[i]
            if self.engine:
                q, k, v = self.engine._project(layer, hidden, rope)
                hidden = self.engine._finish(layer, hidden, _causal_prefill(q, k, v))
            else:
                hidden = layer(hidden)
                if isinstance(hidden, tuple):
                    hidden = hidden[0]
        return hidden[0]

    @torch.inference_mode()
    def build_index(self, token_ids, page_size=64, *, visible_spans=None,
                    excluded_spans=None) -> LocalBlockIndex:
        """Restart attention at each 4K boundary and every visibility cut."""
        start = _clock(self.device)
        if page_size != 64:
            raise ValueError("the local-block adaptation requires 64-token pages")
        n = len(token_ids)
        pages = (n + page_size - 1) // page_size
        width = self.decoder.embed_tokens.weight.size(1)
        vectors = torch.zeros((pages, width), device=self.device, dtype=torch.float32)
        visible = torch.zeros(pages * page_size, dtype=torch.bool, device=self.device)
        for lo, hi in _visible_ranges(n, visible_spans, excluded_spans):
            visible[lo:hi] = True
            while lo < hi:
                end = min(hi, (lo // self.segment_size + 1) * self.segment_size)
                hidden = self._encode(token_ids[lo:end])
                # Pad only the incomplete endpoints to preserve physical page IDs.
                if lo % page_size or end % page_size:
                    hidden = F.pad(hidden, (0, 0, lo % page_size, -end % page_size))
                sums = hidden.reshape(-1, page_size, width).sum(dim=1, dtype=torch.float32)
                first = lo // page_size
                vectors[first:first + len(sums)] += sums
                lo = end
        counts = visible.view(pages, page_size).sum(dim=1)
        vectors.div_(counts.clamp_min(1)[:, None])
        valid = counts > 0
        self.ingest_ms = (_clock(self.device) - start) * 1000
        index = LocalBlockIndex(vectors, valid, self.ingest_ms, self.encoder_digest)
        self.index_bytes = index.index_bytes
        return index

    @torch.inference_mode()
    def route(self, question_ids, index: LocalBlockIndex, eligible_pages, *, top_k=16) -> Route:
        """Rank visible, eligible pages by cosine to the final local question state."""
        start = _clock(self.device)
        if self.encoder_digest != index.encoder_digest:
            raise ValueError("local-block index and encoder digest mismatch")
        if not 1 <= len(question_ids) <= self.segment_size:
            raise ValueError("question must fit one nonempty local segment")
        query = self._encode(question_ids)[-1].float()
        scores = F.cosine_similarity(index.page_vectors, query[None], dim=-1)
        eligible = eligible_page_mask(eligible_pages, len(scores), self.device)
        scores.masked_fill_(~(eligible & index.valid_pages), -torch.inf)
        route = _route(_shortlist(scores, 0), scores, top_k, self.selector_name,
                       index.index_bytes)
        self.route_ms = (_clock(self.device) - start) * 1000
        return replace(route, route_ms=self.route_ms)
