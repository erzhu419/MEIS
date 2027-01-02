"""Shared pre-norm decoder, with independent raw-ID pages and bounded SWA tiles."""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import PAD_ID, ModelConfig


def _segments(
    ids: Tensor, doc_ids: Tensor | None, isolate_query_segment: bool, query_start_idx: int
) -> Tensor | None:
    """Give each contiguous document and isolated query its own segment."""
    split = isolate_query_segment and 0 < query_start_idx < ids.size(1)
    if doc_ids is None and not split:
        return None
    starts = torch.zeros_like(ids, dtype=torch.bool)
    if doc_ids is not None:
        starts[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    if split:
        starts[:, query_start_idx] = True
    return starts.cumsum(dim=1)


class _AttentionPlan:
    """Rotations and masks shared by layers with the same attention pattern."""

    def __init__(self, cfg: ModelConfig, ids: Tensor, segments: Tensor | None, mode: str):
        batch, length = ids.shape
        positions = torch.arange(length, device=ids.device)
        local_pos = positions[None, :]
        if segments is not None:
            reset = F.pad(segments[:, 1:] != segments[:, :-1], (1, 0))
            local_pos = positions - torch.where(reset, positions, 0).cummax(1).values
        dims = torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=ids.device)
        angles = local_pos[:, None, :, None] * (cfg.rope_theta ** (-dims / cfg.head_dim))
        self.cos, self.sin = angles.cos(), angles.sin()

        self.mask = None
        self.doc_slices = []
        self.tiles = []
        if mode == "full_causal":
            if segments is not None:
                if batch > 1 and length <= 512:
                    same = segments[:, :, None] == segments[:, None, :]
                    self.mask = same.tril().unsqueeze(1)
                else:
                    cuts = reset.nonzero().tolist()
                    if cuts:
                        self.doc_slices = [[0] for _ in range(batch)]
                        for row, start in cuts:
                            self.doc_slices[row].append(start)
                        for boundaries in self.doc_slices:
                            boundaries.append(length)
        elif mode == "chunk_local":
            if segments is not None:
                same = segments[:, :, None] == segments[:, None, :]
                self.mask = same.tril().unsqueeze(1)
        elif mode == "tiled_swa":
            # W preceding keys plus the current token. Trim the stencil for
            # tiles with insufficient history or a partial query tail.
            tile, window = cfg.chunk_size, cfg.upper_sliding_window
            offsets = torch.arange(tile, device=ids.device)[:, None] - torch.arange(
                -window, tile, device=ids.device
            )
            stencil = (offsets >= 0) & (offsets <= window)
            for start in range(0, length, tile):
                left, end = max(0, start - window), min(start + tile, length)
                mask = stencil[:end - start, window + left - start:window + end - start]
                if segments is not None:
                    q_seg = segments[:, None, start:end, None]
                    k_seg = segments[:, None, None, left:end]
                    mask = mask & (q_seg == k_seg)
                self.tiles.append((start, end, left, mask))
        else:
            raise ValueError(f"Unknown attention mode: {mode}")

    def rotate(self, x: Tensor) -> Tensor:
        even, odd = x[..., ::2], x[..., 1::2]
        cos, sin = self.cos.to(x.dtype), self.sin.to(x.dtype)
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    def select_rows(self, indices: Tensor) -> _AttentionPlan:
        plan = _AttentionPlan.__new__(_AttentionPlan)
        plan.cos = self.cos.index_select(0, indices)
        plan.sin = self.sin.index_select(0, indices)
        plan.mask = None if self.mask is None else self.mask.index_select(0, indices)
        plan.doc_slices = [self.doc_slices[i] for i in indices.tolist()] if self.doc_slices else []
        plan.tiles = [
            (s, e, l, m if m.ndim == 2 else m.index_select(0, indices))
            for (s, e, l, m) in self.tiles
        ]
        return plan

    def attend(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        if self.tiles:
            parts = [
                F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, left:end], v[:, :, left:end], attn_mask=mask
                )
                for start, end, left, mask in self.tiles
            ]
            return torch.cat(parts, dim=2)
        if self.doc_slices:
            rows = []
            for row, boundaries in enumerate(self.doc_slices):
                parts = []
                for start, end in zip(boundaries, boundaries[1:]):
                    sl = (slice(row, row + 1), slice(None), slice(start, end))
                    parts.append(F.scaled_dot_product_attention(q[sl], k[sl], v[sl], is_causal=True))
                rows.append(torch.cat(parts, dim=2))
            return torch.cat(rows)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=self.mask, is_causal=self.mask is None
        )


class _RMSNorm(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(cfg.d_model))
        self.eps = cfg.norm_eps

    def encode_prefix_batch(
        self,
        input_ids: Tensor,
        segments: Tensor | None,
        *,
        mode: str,
        stop_after_layer: int | None = None,
    ) -> tuple[Tensor, _AttentionPlan, int]:
        """Run embedding (or local encoder) and layers up to stop_after_layer."""
        stop = self.cfg.n_layers if stop_after_layer is None else stop_after_layer
        start = 0
        if mode == "local4_swa12":
            start = self.cfg.encoder_layers
            x = self._local(input_ids, segments, start)
            plan_mode = "tiled_swa"
        else:
            x = self.embedding(input_ids)
            plan_mode = "tiled_swa" if mode == "swa_256" else mode
        plan = _AttentionPlan(self.cfg, input_ids, segments, plan_mode)
        for i in range(start, stop):
            x = self._run_layer(i, x, plan)
        return x, plan, stop

    def finish_suffix_batch(
        self,
        x: Tensor,
        plan: _AttentionPlan,
        start_layer: int,
        gather_rows: Tensor | None = None,
        gather_pos: Tensor | None = None,
    ) -> Tensor:
        """Run remaining decoder layers and project full sequence or gathered positions."""
        for i in range(start_layer, self.cfg.n_layers):
            x = self._run_layer(i, x, plan)
        if gather_rows is not None and gather_pos is not None:
            x = x[gather_rows, gather_pos]
        return self.lm_head(self.norm(x))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        d = cfg.d_model
        self.attn_norm = _RMSNorm(cfg)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp_norm = _RMSNorm(cfg)
        self.gate = nn.Linear(d, cfg.d_ff, bias=False)
        self.up = nn.Linear(d, cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, d, bias=False)

    def encode_prefix_batch(
        self,
        input_ids: Tensor,
        segments: Tensor | None,
        *,
        mode: str,
        stop_after_layer: int | None = None,
    ) -> tuple[Tensor, _AttentionPlan, int]:
        """Run embedding (or local encoder) and layers up to stop_after_layer."""
        stop = self.cfg.n_layers if stop_after_layer is None else stop_after_layer
        start = 0
        if mode == "local4_swa12":
            start = self.cfg.encoder_layers
            x = self._local(input_ids, segments, start)
            plan_mode = "tiled_swa"
        else:
            x = self.embedding(input_ids)
            plan_mode = "tiled_swa" if mode == "swa_256" else mode
        plan = _AttentionPlan(self.cfg, input_ids, segments, plan_mode)
        for i in range(start, stop):
            x = self._run_layer(i, x, plan)
        return x, plan, stop

    def finish_suffix_batch(
        self,
        x: Tensor,
        plan: _AttentionPlan,
        start_layer: int,
        gather_rows: Tensor | None = None,
        gather_pos: Tensor | None = None,
    ) -> Tensor:
        """Run remaining decoder layers and project full sequence or gathered positions."""
        for i in range(start_layer, self.cfg.n_layers):
            x = self._run_layer(i, x, plan)
        if gather_rows is not None and gather_pos is not None:
            x = x[gather_rows, gather_pos]
        return self.lm_head(self.norm(x))

    def forward(self, x: Tensor, plan: _AttentionPlan) -> Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        attn = plan.attend(plan.rotate(q), plan.rotate(k), v)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        h = self.mlp_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class SharedBackbone(nn.Module):
    """Decoder with hooks after the local encoder and at the reader insertion layer."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.layers = nn.ModuleList(_DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self.norm = _RMSNorm(cfg)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tied_embeddings:
            self.lm_head.weight = self.embedding.weight

    def _run_layer(self, i: int, x: Tensor, plan: _AttentionPlan) -> Tensor:
        layer = self.layers[i]
        if self.training and self.cfg.grad_checkpoint_upper and i >= self.cfg.encoder_layers:
            return checkpoint(layer, x, plan, use_reentrant=False)
        return layer(x, plan)

    def _local(self, ids: Tensor, segments: Tensor | None, depth: int) -> Tensor:
        b, length = ids.shape
        size = self.cfg.chunk_size
        padding = (0, -length % size)
        pages = F.pad(ids, padding, value=PAD_ID).reshape(-1, size)
        page_segments = None
        if segments is not None:
            page_segments = F.pad(segments, padding).reshape(-1, size)
        plan = _AttentionPlan(self.cfg, pages, page_segments, "chunk_local")
        x = self.embedding(pages)
        for i in range(depth):
            x = self._run_layer(i, x, plan)
        return x.reshape(b, -1, self.cfg.d_model)[:, :length]

    def encode_chunks(
        self,
        input_ids: Tensor,
        doc_ids: Tensor | None = None,
        *,
        isolate_query_segment: bool = False,
        query_start_idx: int = 0,
    ) -> Tensor:
        """Return [batch, time, width] states before any inter-page operation."""
        segments = _segments(input_ids, doc_ids, isolate_query_segment, query_start_idx)
        return self._local(input_ids, segments, self.cfg.encoder_layers)

    def encode_spans_from_raw_ids(
        self, span_token_ids: Tensor, doc_ids: Tensor | None = None
    ) -> Tensor:
        """Physically replay each independent raw span, starting at position zero."""
        ids = span_token_ids.reshape(-1, span_token_ids.size(-1))
        docs = None if doc_ids is None else doc_ids.reshape_as(ids)
        return self.encode_chunks(ids, docs).reshape(*span_token_ids.shape, self.cfg.d_model)

    def encode_prefix_batch(
        self,
        input_ids: Tensor,
        segments: Tensor | None,
        *,
        mode: str,
        stop_after_layer: int | None = None,
    ) -> tuple[Tensor, _AttentionPlan, int]:
        """Run embedding (or local encoder) and layers up to stop_after_layer."""
        stop = self.cfg.n_layers if stop_after_layer is None else stop_after_layer
        start = 0
        if mode == "local4_swa12":
            start = self.cfg.encoder_layers
            x = self._local(input_ids, segments, start)
            plan_mode = "tiled_swa"
        else:
            x = self.embedding(input_ids)
            plan_mode = "tiled_swa" if mode == "swa_256" else mode
        plan = _AttentionPlan(self.cfg, input_ids, segments, plan_mode)
        for i in range(start, stop):
            x = self._run_layer(i, x, plan)
        return x, plan, stop

    def finish_suffix_batch(
        self,
        x: Tensor,
        plan: _AttentionPlan,
        start_layer: int,
        gather_rows: Tensor | None = None,
        gather_pos: Tensor | None = None,
    ) -> Tensor:
        """Run remaining decoder layers and project full sequence or gathered positions."""
        for i in range(start_layer, self.cfg.n_layers):
            x = self._run_layer(i, x, plan)
        if gather_rows is not None and gather_pos is not None:
            x = x[gather_rows, gather_pos]
        return self.lm_head(self.norm(x))

    def forward(
        self,
        input_ids: Tensor,
        doc_ids: Tensor | None = None,
        *,
        mode: str = "local4_swa12",
        isolate_query_segment: bool = False,
        query_start_idx: int = 0,
        after_encoder: Callable[[Tensor], Tensor] | None = None,
        after_cross_layer: Callable[[Tensor], Tensor] | None = None,
        replay_raw_ids: bool = False,
    ) -> Tensor:
        # Split before the lower encoder as well, so a query starting halfway
        # through a page never inherits a historical value in its residual.
        segments = _segments(input_ids, doc_ids, isolate_query_segment, query_start_idx)
        if mode == "chunk_local":
            x = self._local(input_ids, segments, self.cfg.n_layers)
            return self.lm_head(self.norm(x))

        start = 0
        if mode == "local4_swa12":
            start = self.cfg.encoder_layers
            if replay_raw_ids:
                x = self.encode_spans_from_raw_ids(input_ids, segments)
            else:
                x = self._local(input_ids, segments, start)
            if after_encoder is not None:
                x = after_encoder(x)
            mode = "tiled_swa"
        else:
            x = self.embedding(input_ids)
            if mode == "swa_256":
                mode = "tiled_swa"

        plan = _AttentionPlan(self.cfg, input_ids, segments, mode)
        for i in range(start, self.cfg.n_layers):
            x = self._run_layer(i, x, plan)
            if after_cross_layer is not None and i + 1 == self.cfg.cross_attention_after_layer:
                x = after_cross_layer(x)
        return self.lm_head(self.norm(x))
