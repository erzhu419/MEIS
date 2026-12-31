"""Zero-training Qwen2 RoPE packing for an immutable, physically indexed prefix.

With the tail anchored, sink keys stay at zero and remote keys move up to the
tail. Relative query-to-remote and query-to-local gaps then match contiguous
packing for an intact tail. A common translation cancels in R(q)^T R(k), so
this tests the effect of retaining large absolute positions and the original
sink distance. Both re-prefill policies rebuild contextualized KV from the
same sink, selected remote pages and local tail, at physical or compact positions.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from operator import index
from time import perf_counter
from typing import Any, Literal, Sequence, get_args

import torch
from torch import Tensor

from ..sota_bench.sparse_qwen import (
    PrefixState, SparseQwenEngine, _Online, _head_lists, _kv_groups,
)


Policy = Literal["baseline_physical_pos", "recomp_contiguous_all",
                 "recomp_remote_pack_to_tail", "recomp_head_adaptive",
                 "recomp_reprefill_physical_pos", "recomp_reprefill_selected"]
POLICIES = get_args(Policy)
REPREFILL_POLICIES = ("recomp_reprefill_physical_pos", "recomp_reprefill_selected")
_Ids = Sequence[int] | Tensor


def rotate_half(x: Tensor) -> Tensor:
    """Qwen2 pairs dimension i with i + D/2."""
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def rotate_keys_delta(k_rope: Tensor, delta_pos: Tensor | int, inv_freq: Tensor) -> Tensor:
    """Apply R(new - old) to already rotated keys in FP32.

    FP32 keys use FP64 phases so long shifts retain sub-token precision.
    Rotation cannot recover bits already lost to cache quantization.
    For [..., H, K, P, D] keys, [H, K] shifts omit the within-page axis.
    Use [..., H, K, 1] for explicit page shifts or [..., H, K, P] per token.
    """
    if inv_freq.ndim != 1 or inv_freq.numel() * 2 != k_rope.size(-1):
        raise ValueError("expected one inverse frequency per pair of key dimensions")
    # Branch on dtype to avoid synchronizing the GPU to inspect the largest shift.
    phase_dtype = torch.float64 if k_rope.dtype == torch.float32 else torch.float32
    delta = torch.as_tensor(delta_pos, device=k_rope.device, dtype=phase_dtype)
    page_axes = k_rope.shape[:-2]
    if (2 <= delta.ndim <= len(page_axes)
            and all(a == 1 or a == b for a, b in zip(delta.shape, page_axes[-delta.ndim:]))):
        delta = delta.unsqueeze(-1)
    angles = delta[..., None] * inv_freq.to(device=k_rope.device, dtype=phase_dtype)
    cos, sin = angles.cos().float(), angles.sin().float()
    x = k_rope.float()
    out = x * torch.cat((cos, cos), -1) + rotate_half(x) * torch.cat((sin, sin), -1)
    return out.to(k_rope.dtype)


@dataclass(frozen=True)
class RecompressionPositions:
    pages: Tensor             # [..., K], chronological, unused slots are -1
    remote_starts: Tensor     # [..., K]
    fixed_positions: Tensor   # [..., fixed]
    question_start: Tensor    # [...]


def recompression_positions(
    pages: Tensor, fixed_tokens: Tensor, *, page_size: int, sink_len: int,
    prefix_len: int, policy: Policy,
) -> RecompressionPositions:
    """Plan each route independently. Missing or repeated pages consume no space."""
    if policy not in POLICIES:
        raise ValueError(f"unknown recompression policy {policy!r}")
    pad = prefix_len + 1
    ordered = pages.long().masked_fill(pages < 0, pad).sort(-1).values
    if ordered.size(-1) > 1:
        duplicate = ordered[..., 1:] == ordered[..., :-1]
        ordered = torch.cat((ordered[..., :1], ordered[..., 1:].masked_fill(duplicate, pad)), -1)
        ordered = ordered.sort(-1).values
    valid = ordered != pad
    ordered = ordered.masked_fill(~valid, -1)
    width = valid.sum(-1) * page_size
    offsets = torch.arange(pages.size(-1), device=pages.device) * page_size
    fixed = fixed_tokens.expand(*width.shape, -1)
    question = torch.full_like(width, prefix_len)
    local = fixed_tokens >= sink_len
    if policy in ("baseline_physical_pos", "recomp_reprefill_physical_pos"):
        starts = ordered * page_size
    elif policy == "recomp_remote_pack_to_tail":
        anchor = fixed_tokens.masked_fill(~local, prefix_len).amin() if fixed_tokens.numel() else prefix_len
        starts = (anchor - width).clamp_min(0)[..., None] + offsets
    else:
        # Shared pages give a single layout. A ragged beam packs by actual
        # valid count per head and query, including an entirely empty head.
        # Only surviving sink tokens occupy slots before the remote pages.
        starts = ((~local).sum() + offsets).expand_as(ordered)
        fixed = torch.arange(fixed_tokens.numel(), device=fixed_tokens.device) + local * width[..., None]
        question = width + fixed_tokens.numel()
    return RecompressionPositions(ordered, starts.masked_fill(~valid, -1), fixed, question)


class _RecompressedOnline(_Online):
    """Route with physical queries and keep a private, physical online KV cache.

    A fresh coordinate frame per query lets a dynamic beam change its valid
    count without rewriting previous question keys or sharing a GQA head's
    shift across distinct query heads. Dense steps retain the frozen semantics.
    """

    def __init__(self, engine: SparseQwenEngine, state: PrefixState, policy: Policy,
                 method: str, top_k: int, forced_pages: Sequence[int] | None,
                 beam_width: int | None, dense_early_layers: int | None, obs_window: int):
        if policy not in POLICIES:
            raise ValueError(f"unknown recompression policy {policy!r}")
        super().__init__(state, engine.heads, method, top_k, forced_pages,
                         beam_width, dense_early_layers, obs_window)
        if method in ("forced_pages", "streaming_llm"):
            # The frozen selector has already removed duplicates and ineligible IDs.
            self.fixed = self.fixed[..., :self.top_k]
            self.top_k = self.fixed.size(-1)
        elif method == "full_kv":
            self.top_k = state.n_eligible_remote
        self.policy = policy
        self.sink_len = min(state.prefix_len, engine.sink_pages * state.page_size)
        self.inv_freq = engine.model.model.rotary_emb.inv_freq.float()
        self.ms = 0.0
        self.events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.maxima = state.next_position.new_zeros(2)
        self.physical = False

    def first_physical_position(self, prompt_pos: Tensor) -> int:
        """Earliest attended position, even if the sink was excluded."""
        state = self.state
        if state.visible_tokens is None:
            return 0 if state.prefix_len else prompt_pos.min().item()
        static = self.method == "streaming_llm" or (self.method == "forced_pages" and not self.early)
        tokens = state.fixed_tokens if static else state.visible_tokens
        first = tokens[0].item() if tokens.numel() else prompt_pos.min().item()
        if static and first and self.fixed.numel():
            first = min(first, self.fixed.min().item() * state.page_size)
        return first

    def attend(self, i: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        prompt = i not in self.kv
        if (self.policy == "baseline_physical_pos" or self.method == "full_kv"
                or (i < self.early and self.method != "streaming_llm")
                or (prompt and (self.method == "snapkv"
                                or (self.method == "quest_decode" and q.size(2) > 1)))):
            self.physical = True
            return super().attend(i, q, k, v)
        if not prompt:
            old_k, old_v = self.kv[i]
            k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        self.kv[i] = k, v
        outputs = []
        end = k.size(2) - q.size(2)
        # Bound the per-query gather for dynamic beams. Static routes share
        # a single set of keys across the whole prompt block.
        chunk = 32 if self.method in ("forced_pages", "streaming_llm", "snapkv") else 4
        for block in q.split(chunk, dim=2):
            end += block.size(2)
            pages = self.select(i, block, prompt=prompt)
            self.record(i, pages, prompt=prompt)
            outputs.append(self._attend_block(i, block, k[:, :, :end], v[:, :, :end], pages[0]))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=2)

    def _attend_block(self, i: int, q: Tensor, k: Tensor, v: Tensor, pages: Tensor) -> Tensor:
        state, layer = self.state, self.state.layers[i]
        fixed, p = state.fixed_tokens, state.page_size
        # Keep shared routes at KV-head resolution. Adaptive routes gather
        # independently, even when two heads use the same physical KV head.
        if self.method in ("forced_pages", "streaming_llm") and self.policy != "recomp_head_adaptive":
            pages = pages[:1]
            groups = torch.arange(layer.k.size(1), device=q.device)
        else:
            groups = _kv_groups(q, layer.k)
        heads, dim = q.size(1), q.size(-1)
        length, end = q.size(2), k.size(2)
        if q.is_cuda:
            start, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(q.device))
        else:
            before = perf_counter()
        layout = recompression_positions(pages, fixed, page_size=p, sink_len=self.sink_len,
                                         prefix_len=state.prefix_len, policy=self.policy)
        shift = layout.question_start - state.prefix_len
        query = q[0]
        online = k[0, groups, None]
        shared = layer.k.index_select(2, fixed)[0, groups, None]
        if self.policy != "recomp_remote_pack_to_tail":
            query = rotate_keys_delta(query, shift, self.inv_freq)
            online = rotate_keys_delta(online, shift[..., None], self.inv_freq)
            shared = rotate_keys_delta(shared, layout.fixed_positions - fixed, self.inv_freq)
        ids = layout.pages
        if ids.size(-1):
            # Masked lanes read a safe eligible page, never excluded KV.
            safe = torch.where(ids >= 0, ids, state.eligible_page_ids[0])

            def gather(cache: Tensor) -> Tensor:
                blocks = cache[0, :, :state.n_remote * p].unflatten(1, (state.n_remote, p))
                return blocks[groups[:, None, None], safe]

            delta = (layout.remote_starts - ids * p)[..., None]
            remote = rotate_keys_delta(gather(layer.k), delta, self.inv_freq).flatten(-3, -2)
        if q.is_cuda:
            finish.record(torch.cuda.current_stream(q.device))
            self.events.append((start, finish))
        else:
            self.ms += (perf_counter() - before) * 1000

        # Shared keys and selected remote keys enter a single FP32 softmax.
        # Fold rows sharing a layout into the matmul, avoiding a copy of the
        # selected keys for each query in a long static prompt.
        query = query.float().reshape(len(groups), pages.size(1), -1, dim)
        scores = (query @ torch.cat((shared, online), -2).float().mT).view(heads, length, -1)
        if length > 1:
            future = torch.ones(length, length, dtype=torch.bool, device=q.device).triu_(1)
            scores[..., -length:].masked_fill_(future, -torch.inf)
        n_shared = scores.size(-1)
        if ids.size(-1):
            selected = (query @ remote.float().mT).view(heads, length, -1)
            selected.masked_fill_((ids < 0).repeat_interleave(p, -1), -torch.inf)
            scores = torch.cat((scores, selected), -1)
        weights = (scores * (dim ** -0.5)).softmax(-1)
        values = torch.cat((layer.v.index_select(2, fixed), v), 2)[0, groups]
        result = weights[..., :n_shared].reshape(len(groups), -1, n_shared) @ values.float()
        result = result.view(heads, length, dim)
        if ids.size(-1):
            remote_v = gather(layer.v).flatten(-3, -2).float()
            remote_w = weights[..., n_shared:].reshape(*query.shape[:-1], -1)
            result += (remote_w @ remote_v).view_as(result)

        last = layout.question_start + (end - 1 if pages.size(1) == 1 else
                                        torch.arange(end - length, end, device=q.device))
        first = layout.question_start
        if fixed.numel():
            first = torch.minimum(first, layout.fixed_positions[..., 0])
        if ids.size(-1):
            first = torch.where(ids[..., 0] >= 0, torch.minimum(first, layout.remote_starts[..., 0]), first)
        self.maxima = torch.maximum(self.maxima, torch.stack((last.amax(), (last - first).amax())))
        return result.unsqueeze(0).to(q.dtype)


class _QuestionSelector(_Online):
    def attend(self, i: int, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Quest-decode uses a dense multi-token prompt. Probe its final query
        # without ever feeding a generated token into the physical selector.
        if self.method == "quest_decode" and i >= self.early and q.size(2) > 1:
            self.record(i, self.select(i, q[:, :, -1:], prompt=True), prompt=True)
        return super().attend(i, q, k, v)


def _reprefill_pages(
    engine: SparseQwenEngine, state: PrefixState, question_ids: _Ids, method: str, top_k: int,
    forced_pages: Sequence[int] | None = None, beam_width: int | None = None,
    dense_early_layers: int | None = None, obs_window: int = 32, page_cap: int | None = None,
) -> tuple[list[int], float]:
    """Select one chronological route using only the original prefix and question."""
    cap = 2 * top_k if page_cap is None else page_cap
    if top_k < 0 or cap < 0:
        raise ValueError("top_k and reprefill_page_cap must be nonnegative")
    if method == "streaming_llm":
        return [], 0.
    if method == "forced_pages":
        # Filter before consuming budget. Avoid materializing all L/P eligible IDs.
        pages: set[int] = set()
        for raw in (forced_pages if forced_pages is not None else ()):
            if len(pages) == top_k:
                break
            # Scalar tensor indices must compare by value in both sets.
            page = index(raw)
            if engine.sink_pages <= page < state.n_remote and page not in state.excluded_pages:
                pages.add(page)
        return sorted(pages), 0.
    if method == "full_kv":
        # All eligible pages tie, so take the earliest ones within the same cap.
        return state.eligible_page_ids[:cap].tolist(), float(state.n_eligible_remote)

    selector = _QuestionSelector(state, engine.heads, method, top_k, None, beam_width,
                                 dense_early_layers, obs_window)
    ids, pos = engine._inputs(question_ids, None, state.next_position)
    engine._forward(selector, ids, pos, last_only=True)
    # Each (layer, head) votes once per page on the final question query.
    # SnapKV supplies the frozen observation-window route, dense layers abstain.
    routes = torch.cat([row.flatten() for row in selector.last.values()]).tolist()
    votes = Counter(p for p in routes if p >= 0)
    ranked = sorted(votes, key=lambda p: (-votes[p], p))
    return sorted(ranked[:cap]), selector.j_rt()


def _compact_prefix_ids(
    state: PrefixState, prefix_ids: _Ids, selected_pages: Sequence[int], sink_pages: int,
) -> tuple[_Ids, list[int]]:
    """Return the selected token IDs and their strictly increasing physical positions."""
    if isinstance(prefix_ids, Tensor):
        if prefix_ids.ndim == 2 and prefix_ids.size(0) == 1:
            prefix_ids = prefix_ids[0]
        if prefix_ids.ndim != 1:
            raise ValueError("expected prefix_ids with shape [T] or [1,T]")
    if len(prefix_ids) != state.prefix_len:
        raise ValueError("prefix_ids length must match the physical prefix")
    if state.excluded_pages.intersection(selected_pages):
        raise ValueError("selected pages include an excluded page")
    if any(page < sink_pages or page >= state.n_remote for page in selected_pages):
        raise ValueError("selected page outside the remote region")
    # fixed_tokens already omits exclusions in either boundary and counts
    # overlapping sink and tail positions only once, even for short prefixes.
    fixed = state.fixed_tokens.tolist()
    p = state.page_size
    cut = bisect_left(fixed, state.n_remote * p)
    remote = [page * p + offset for page in sorted(set(selected_pages)) for offset in range(p)]
    indices = fixed[:cut] + remote + fixed[cut:]
    if isinstance(prefix_ids, Tensor):
        tokens = prefix_ids.index_select(0, prefix_ids.new_tensor(indices, dtype=torch.long))
    else:
        tokens = [prefix_ids[i] for i in indices]
    return tokens, indices


class RecompressedSparseQwenEngine:
    """Reuse the frozen projections, routing and prefix. Each call owns its online state.

    Packing assumes ordinary zero-based unit-stride prefill coordinates. The
    physical baseline also accepts custom online position IDs.
    """

    def __init__(self, engine: SparseQwenEngine):
        self.engine = engine

    def forward_logits_recompressed(
        self, prefix_state: PrefixState, question_ids: _Ids, *,
        policy: Policy = "baseline_physical_pos", method: str = "forced_pages",
        top_k: int = 4, forced_pages: Sequence[int] | None = None, beam_width: int | None = None,
        dense_early_layers: int | None = None, obs_window: int = 32, position_ids: _Ids | None = None,
        prefix_ids: _Ids | None = None, reprefill_page_cap: int | None = None,
    ) -> dict[str, Any]:
        """Return all causal question logits and the generation diagnostics."""
        return self._run(prefix_state, question_ids, policy, method, top_k, forced_pages,
                         beam_width, dense_early_layers, obs_window, position_ids, 0, (),
                         prefix_ids, reprefill_page_cap)

    def generate_recompressed(
        self, prefix_state: PrefixState, question_ids: _Ids, *,
        policy: Policy = "baseline_physical_pos", method: str = "forced_pages",
        top_k: int = 4, max_new_tokens: int = 16, forced_pages: Sequence[int] | None = None,
        beam_width: int | None = None, dense_early_layers: int | None = None,
        stop_token_ids: Sequence[int] | None = None, obs_window: int = 32,
        position_ids: _Ids | None = None, prefix_ids: _Ids | None = None,
        reprefill_page_cap: int | None = None,
    ) -> dict[str, Any]:
        """Greedy decoding with per-call CUDA memory measurements in MiB.

        prefill_alloc_mb includes the resident model and both prefixes when
        re-prefilling. decode_peak_vram_mb is the absolute peak during the
        online question and greedy steps. Re-prefill reports physical page IDs,
        with separate timings for route extraction and compact prefix creation.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if stop_token_ids is None:
            eos = getattr(self.engine.model.generation_config, "eos_token_id", None)
            if eos is None:
                eos = getattr(self.engine.tokenizer, "eos_token_id", None)
            stop_token_ids = [eos] if isinstance(eos, int) else eos or ()
        return self._run(prefix_state, question_ids, policy, method, top_k, forced_pages,
                         beam_width, dense_early_layers, obs_window, position_ids, max_new_tokens,
                         stop_token_ids, prefix_ids, reprefill_page_cap)

    def _reprefill(
        self, state: PrefixState, prefix_ids: _Ids, question_ids: _Ids, method: str, top_k: int,
        forced_pages: Sequence[int] | None, beam_width: int | None, dense_early_layers: int | None,
        obs_window: int, page_cap: int | None, *, physical: bool,
    ) -> tuple[SparseQwenEngine, PrefixState, int, dict[str, Any]]:
        engine = self.engine
        start = engine._time()
        pages, j_rt = _reprefill_pages(engine, state, question_ids, method, top_k, forced_pages,
                                       beam_width, dense_early_layers, obs_window, page_cap)
        routed = engine._time()
        tokens, indices = _compact_prefix_ids(state, prefix_ids, pages, engine.sink_pages)
        reader = SparseQwenEngine(engine.model, engine.tokenizer, page_size=state.page_size,
                                  sink_pages=engine.sink_pages, local_window=len(tokens))
        compact = reader.prefill_prefix(tokens, position_ids=indices if physical else None)
        first = 0
        if physical:
            # Exclusions may remove either endpoint. The question still follows
            # the original prefix, even if no prefix tokens were retained.
            compact.next_position = state.next_position.clone()
            first = indices[0] if indices else state.prefix_len
        elapsed = (reader._time() - routed) * 1000
        # Every compact head now attends to the same original physical pages.
        heads = {i: [pages.copy() for _ in range(engine.heads)] for i in range(len(state.layers))}
        diagnostics = dict(
            reprefill_route_ms=(routed - start) * 1000, reprefill_ms=elapsed,
            compact_prefix_len=compact.prefix_len, prefill_ms=state.prefill_ms,
            selected_pages_last=heads, selected_pages_union={i: pages.copy() for i in heads},
            late_layer_query_pages={i: rows for i, rows in heads.items() if 20 <= i <= 27},
            forced_pages=pages if method == "forced_pages" else None,
            effective_top_k=len(pages), n_eligible_remote=state.n_eligible_remote, j_rt=j_rt,
        )
        return reader, compact, first, diagnostics

    @torch.inference_mode()
    def _run(self, state: PrefixState, question_ids: _Ids, policy: Policy,
             method: str, top_k: int, forced_pages: Sequence[int] | None, beam_width: int | None,
             dense_early_layers: int | None, obs_window: int, position_ids: _Ids | None,
             limit: int, stops: Sequence[int], prefix_ids: _Ids | None,
             reprefill_page_cap: int | None) -> dict[str, Any]:
        engine = self.engine
        if policy != "baseline_physical_pos" and (
                position_ids is not None or state.next_position.item() != state.prefix_len):
            raise ValueError("recompression requires standard physical position IDs")
        diagnostics = {}
        first = None
        if policy in REPREFILL_POLICIES:
            if prefix_ids is None:
                raise ValueError(f"{policy} requires prefix_ids")
            engine, state, first, diagnostics = self._reprefill(
                state, prefix_ids, question_ids, method, top_k, forced_pages, beam_width,
                dense_early_layers, obs_window, reprefill_page_cap,
                physical=policy == "recomp_reprefill_physical_pos",
            )
            method = "full_kv"
        prefill_alloc = 0
        if engine.device.type == "cuda":
            torch.cuda.synchronize(engine.device)
            prefill_alloc = torch.cuda.memory_allocated(engine.device)
            torch.cuda.reset_peak_memory_stats(engine.device)
        start = perf_counter()
        run = _RecompressedOnline(engine, state, policy, method, top_k, forced_pages,
                                  beam_width, dense_early_layers, obs_window)
        ids, pos = engine._inputs(question_ids, position_ids, state.next_position)
        prompt_pos = pos
        output = []
        for step in range(limit or 1):
            logits = engine._forward(run, ids, pos, last_only=bool(limit))
            if not limit:
                break
            ids = logits.argmax(-1)
            output.append(ids.item())
            if output[-1] in stops or step + 1 == limit:
                break
            pos = pos[:, -1:] + 1
        elapsed = (engine._time() - start) * 1000  # Synchronizes CUDA before reading the peak.
        peak = torch.cuda.max_memory_allocated(engine.device) if engine.device.type == "cuda" else 0
        text = ""
        if output and engine.tokenizer is not None:
            if hasattr(engine.tokenizer, "all_special_ids"):
                text = engine.tokenizer.decode(output, skip_special_tokens=True)
            else:
                text = engine.tokenizer.decode([token for token in output if token not in stops])
        absolute, relative = run.maxima.tolist()
        if run.physical:
            # Dense prompt steps may be followed exclusively by compact decode.
            last = prompt_pos.max().item()
            if (policy == "baseline_physical_pos" or method == "full_kv"
                    or (run.early and method != "streaming_llm")):
                last = max(last, pos.max().item())
            if first is None:
                first = run.first_physical_position(prompt_pos)
            absolute, relative = max(absolute, last), max(relative, last - first)
        result = dict(
            token_ids=output, text=text, selected_pages_last=_head_lists(run.last),
            selected_pages_union={i: [p for p, hit in enumerate(row) if hit]
                                  for i, row in enumerate(run.union[:, 1:].tolist())},
            late_layer_query_pages=_head_lists(run.late), j_rt=run.j_rt(),
            forced_pages=run.fixed[0, 0, 0].tolist() if method == "forced_pages" else None,
            effective_top_k=run.top_k,
            n_eligible_remote=state.n_eligible_remote, prefill_ms=state.prefill_ms,
            prefill_alloc_mb=prefill_alloc / 2**20, decode_peak_vram_mb=peak / 2**20,
            peak_vram_mb=peak / 2**20, decode_ms_per_tok=elapsed / (len(output) or ids.size(1)),
            recomp_ms=run.ms + sum(a.elapsed_time(b) for a, b in run.events),
            max_abs_pos=absolute, max_rel_pos=relative,
        )
        result.update(diagnostics)
        if not limit:
            result["logits"] = logits
        return result
