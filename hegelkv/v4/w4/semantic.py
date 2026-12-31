"""Frozen compact page embeddings and shortlist-only causal late interaction."""
from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
import math
from pathlib import Path
import random
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .contracts import file_or_dir_digest, strip_prompt_wrappers


BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def _clock(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.current_stream(device).synchronize()
    return perf_counter()


def derangement_indices(n: int, seed: int = 42) -> list[int]:
    """Shuffle a single cycle so every item receives another item's signal."""
    if n < 2:
        raise ValueError("shuffled queries require at least two items")
    cycle = list(range(n))
    random.Random(seed).shuffle(cycle)
    perm = [0] * n
    for i, src in enumerate(cycle):
        perm[src] = cycle[i - 1]
    return perm


def _page_ids(ranking) -> list[int]:
    """Allow both scored rankings and already ordered physical page IDs."""
    return list(dict.fromkeys(int(v[0] if isinstance(v, (tuple, list)) else v) for v in ranking))


def _rank(scores: Mapping[int, float]) -> list[int]:
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("non-finite retrieval score")
    return sorted(scores, key=lambda page: (-scores[page], page))


def _rrf(a: Sequence[int], b: Sequence[int]) -> list[int]:
    scores = {}
    for ranking in (a, b):
        for rank, page in enumerate(ranking, 1):
            scores[page] = scores.get(page, 0.0) + 1 / (60 + rank)
    return _rank(scores)


def build_rrf_and_split_proposals(
    bm25_ranked, dense_ranked, *, pool_k: int = 64, top_k: int = 16,
) -> dict[str, list[int]]:
    """Construct three selectors using the same BM25 and dense rank orders."""
    if not 0 < top_k <= pool_k:
        raise ValueError("expected 0 < top_k <= pool_k")
    lexical, dense = _page_ids(bm25_ranked), _page_ids(dense_ranked)
    bm_pool, dense_pool = lexical[:pool_k], dense[:pool_k]
    proposals = _rrf(bm_pool, dense_pool)[:pool_k]
    # Keep scanning after collisions. A short dense list can be filled from
    # the remaining lexical candidates without spending a slot twice.
    split = list(dict.fromkeys(lexical[:top_k // 2] + dense + lexical))[:top_k]
    return {
        "dense_64": dense_pool, "bm25_64": bm_pool, "proposals_64": proposals,
        "A4": dense[:top_k], "A5": proposals[:top_k], "A6": split,
    }


def _model_digest(model: nn.Module) -> str:
    """Identify injected weights or a locally cached HF model without a path."""
    h = hashlib.sha256(type(model).__qualname__.encode())
    for name, value in model.state_dict().items():
        h.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


class CompactSemanticIndex:
    """Reuse one frozen BGE encoder across independent calls to build()."""

    def __init__(
        self, model_path: str | Path = "BAAI/bge-small-en-v1.5", *,
        model: nn.Module | None = None, tokenizer=None, device="auto", dtype=None,
        page_size: int = 64, halo_tokens: int = 16, batch_size: int = 64,
    ):
        if page_size < 1 or batch_size < 1 or halo_tokens < 0:
            raise ValueError("require positive page and batch sizes and a nonnegative halo")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        types = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        self.dtype = types.get(dtype, dtype)
        if self.dtype not in types.values():
            raise ValueError("expected fp16, bf16 or fp32")
        if (model is None) != (tokenizer is None):
            raise ValueError("supply model and tokenizer together")
        if model is None:
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            model = AutoModel.from_pretrained(model_path, local_files_only=True)
            digest = file_or_dir_digest(model_path)
            self.encoder_digest = digest if digest != "missing" else _model_digest(model)
        else:
            self.encoder_digest = _model_digest(model)
        self.model = model.eval().requires_grad_(False).to(device=self.device, dtype=self.dtype)
        self.tokenizer = tokenizer
        self.page_size, self.halo_tokens, self.batch_size = page_size, halo_tokens, batch_size
        self._clear()

    def _clear(self):
        self.page_ids = ()
        size = getattr(getattr(self.model, "config", None), "hidden_size", 0)
        self.page_vecs = torch.empty((0, size), dtype=self.dtype, device=self.device)
        self.ingest_ms = 0.0
        self.retokenization_count = 0

    @property
    def num_pages(self) -> int:
        return len(self.page_ids)

    @property
    def dense_index_bytes(self) -> int:
        return self.page_vecs.numel() * self.page_vecs.element_size()

    def _encode(self, texts: Sequence[str]) -> Tensor:
        batches = []
        # A local tokenizer can have an unbounded model_max_length sentinel.
        # The reader's token count does not bound the number of BGE wordpieces.
        limit = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        options = {}
        if limit:
            options["max_length"] = min(limit, getattr(self.tokenizer, "model_max_length", limit))
        for start in range(0, len(texts), self.batch_size):
            batch = self.tokenizer(
                texts[start:start + self.batch_size], padding=True, truncation=True,
                return_tensors="pt", **options,
            )
            result = self.model(**{key: t.to(self.device) for key, t in batch.items()})
            cls = result.last_hidden_state[:, 0]
            batches.append(F.normalize(cls.float(), dim=-1).to(self.dtype))
        vectors = torch.cat(batches) if batches else self.page_vecs[:0]
        if not torch.isfinite(vectors).all():
            raise ValueError("non-finite compact encoder output")
        return vectors

    @torch.inference_mode()
    def build(
        self, token_ids: Sequence[int], reader_tokenizer, *,
        visible_spans: Sequence[tuple[int, int]] | None = None,
        halo_tokens: int | None = None, strip_wrappers_suite: str | None = None,
    ) -> CompactSemanticIndex:
        """Index only visible center pages, respecting every half-open span boundary.

        Windows are sliced before decoding. Even adjacent visible spans represent
        distinct causal regions. A page split by a cut has each fragment encoded
        independently, then pooled in proportion to its visible center length.
        """
        start = _clock(self.device)
        self._clear()
        halo = self.halo_tokens if halo_tokens is None else halo_tokens
        if halo < 0:
            raise ValueError("halo_tokens must be nonnegative")
        if visible_spans is None:
            visible_spans = [(0, len(token_ids))] if len(token_ids) else []
        prev = 0
        for lo, hi in visible_spans:
            if not prev <= lo < hi <= len(token_ids):
                raise ValueError("visible spans must be ordered, disjoint and within the prefix")
            prev = hi

        texts, page_rows, lengths = [], {}, []
        width = self.page_size
        for lo, hi in visible_spans:
            for page in range(lo // width, (hi - 1) // width + 1):
                left, right = max(lo, page * width), min(hi, (page + 1) * width)
                window = token_ids[max(lo, left - halo):min(hi, right + halo)]
                text = reader_tokenizer.decode(list(map(int, window)))
                if strip_wrappers_suite is not None:
                    text = strip_prompt_wrappers(text, strip_wrappers_suite)
                page_rows.setdefault(page, []).append(len(texts))
                lengths.append(right - left)
                texts.append(text)
        vectors = self._encode(texts)
        if len(page_rows) != len(texts):
            pooled = []
            for rows in page_rows.values():
                if len(rows) == 1:
                    pooled.append(vectors[rows[0]])
                else:
                    center = sum(vectors[i].float() * lengths[i] for i in rows)
                    pooled.append(F.normalize(center, dim=-1).to(self.dtype))
            vectors = torch.stack(pooled)
        self.page_ids, self.page_vecs = tuple(page_rows), vectors
        self.retokenization_count = len(texts)
        self.ingest_ms = (_clock(self.device) - start) * 1000
        return self

    @torch.inference_mode()
    def encode_queries_batch(
        self, query_texts: Sequence[str], *, instruction: str = BGE_QUERY_INSTRUCTION,
        strip_wrappers_suite: str | None = None, shuffled_query: bool = False, seed: int = 42,
    ) -> Tensor:
        """Encode each question once. The null permutes only query vectors."""
        if strip_wrappers_suite is not None:
            query_texts = [strip_prompt_wrappers(q, strip_wrappers_suite) for q in query_texts]
        vectors = self._encode([instruction + q for q in query_texts])
        if shuffled_query:
            vectors = vectors[derangement_indices(len(vectors), seed)]
        return vectors

    @torch.inference_mode()
    def score_embedding(
        self, query_vec: Tensor, *, eligible_pages: Sequence[int],
    ) -> list[tuple[int, float]]:
        if not self.num_pages:
            return []
        # Compact storage rounds vector lengths slightly away from one.
        query = query_vec.to(device=self.device, dtype=torch.float32)
        cosines = F.cosine_similarity(self.page_vecs.float(), query, dim=-1)
        eligible = set(map(int, eligible_pages))
        scores = {p: s for p, s in zip(self.page_ids, cosines.tolist()) if p in eligible}
        return [(page, scores[page]) for page in _rank(scores)]

    def score_query(
        self, query_text: str, *, eligible_pages: Sequence[int],
        instruction: str = BGE_QUERY_INSTRUCTION, strip_wrappers_suite: str | None = None,
    ) -> tuple[list[tuple[int, float]], float]:
        start = _clock(self.device)
        vec = self.encode_queries_batch(
            [query_text], instruction=instruction, strip_wrappers_suite=strip_wrappers_suite,
        )[0]
        ranked = self.score_embedding(vec, eligible_pages=eligible_pages)
        return ranked, (_clock(self.device) - start) * 1000


class ShortlistMaxSimReranker:
    """Contextualize only the question and up to 64 center pages with early Qwen layers."""

    def __init__(
        self, model: nn.Module, *, num_layers: int = 2, idf_cap: float = 5.0,
        page_size: int = 64,
    ):
        model.eval().requires_grad_(False)
        self.core = getattr(model, "model", model)
        if (not 1 <= num_layers <= len(self.core.layers) or page_size < 1
                or not math.isfinite(idf_cap) or idf_cap <= 0):
            raise ValueError("invalid layer count, page size or IDF cap")
        self.device = self.core.embed_tokens.weight.device
        self.num_layers, self.idf_cap, self.page_size = num_layers, idf_cap, page_size

    def _encode(self, ids: Tensor) -> Tensor:
        """Each row starts at zero. No shared history, padding, LM head or final norm."""
        hidden = self.core.embed_tokens(ids)
        length = ids.size(1)
        positions = torch.arange(length, device=ids.device).expand_as(ids)
        kwargs = {"position_ids": positions}
        if hasattr(self.core, "rotary_emb"):
            kwargs["position_embeddings"] = self.core.rotary_emb(hidden, positions)
        # Direct layer calls bypass the HF model's usual causal mask creation.
        # Flash attention handles causality internally for these unpadded rows.
        backend = getattr(getattr(self.core, "config", None), "_attn_implementation", "")
        mask = None
        if not str(backend).startswith("flash_attention"):
            mask = hidden.new_full((length, length), torch.finfo(hidden.dtype).min).triu_(1)
            mask = mask[None, None]
        for i in range(self.num_layers):
            out = self.core.layers[i](hidden, attention_mask=mask, **kwargs)
            hidden = out[0] if isinstance(out, tuple) else out
        return F.normalize(hidden.float(), dim=-1)

    @torch.inference_mode()
    def rerank(
        self, token_ids: Sequence[int], query_ids: Sequence[int], proposal_ids: Sequence[int], *,
        idf: Mapping[int, float] | None = None, content_token_ids: Collection[int] | None = None,
        top_k: int = 16, candidate_order_shuffle_control: bool = False,
        shuffled_query_ids: Sequence[int] | None = None, seed: int = 42,
    ) -> tuple[list[int], dict]:
        """Pass IDF and content IDs for the active (possibly shuffled) query.

        All input tokens participate in contextualization. Only the designated
        content terms contribute to MaxSim, with repetition preserved. Omitting
        the filter treats the supplied query as content-only.
        """
        start = _clock(self.device)
        if shuffled_query_ids is not None:
            query_ids = shuffled_query_ids
        query_ids = list(map(int, query_ids))
        if not len(query_ids) or top_k < 1:
            raise ValueError("require a nonempty query and positive top_k")
        proposals = _page_ids(proposal_ids)[:64]
        inspection = list(proposals)
        if candidate_order_shuffle_control and len(proposals) > 1:
            inspection = [proposals[i] for i in derangement_indices(len(proposals), seed)]
        # Group by physical width so a clipped final page never gains padding.
        groups = {}
        for page in inspection:
            left = page * self.page_size
            if not 0 <= left < len(token_ids):
                raise ValueError(f"page {page} lies outside the prefix")
            center = list(map(int, token_ids[left:left + self.page_size]))
            groups.setdefault(len(center), []).append((page, center))

        h2d_bytes = 0

        def transfer(data, dtype):
            nonlocal h2d_bytes
            t = torch.tensor(data, dtype=dtype, device="cpu")
            if self.device.type == "cuda":
                h2d_bytes += t.nbytes
            return t.to(self.device)

        scores = {}
        if proposals:
            query = self._encode(transfer([query_ids], torch.long))[0]
            weights = transfer([
                min(self.idf_cap, (idf or {}).get(t, 1.0))
                if content_token_ids is None or t in content_token_ids else 0.0
                for t in query_ids
            ], torch.float32)
            for group in groups.values():
                pages, centers = zip(*group)
                vecs = self._encode(transfer(centers, torch.long))
                # [page, center token, question token] -> [page, question token]
                best = (vecs @ query.T).amax(dim=1)
                scores.update(zip(pages, (best * weights).sum(-1).tolist()))
        maxsim = _rank(scores)
        fused = _rrf(proposals, maxsim)
        return fused[:top_k], {
            "pages_inspected": len(proposals), "h2d_bytes": h2d_bytes,
            "candidate_order_shuffle_control": candidate_order_shuffle_control,
            "query_shuffle_control": shuffled_query_ids is not None,
            "maxsim_scores": {str(page): scores[page] for page in maxsim},
            "maxsim_ranked": maxsim, "fused_ranked": fused,
            "rerank_ms": (_clock(self.device) - start) * 1000,
        }
