"""Matched KU and R6 reader diagnostics for a local Qwen2.5-3B-Instruct.

Use python -m hegelkv.sota_bench.diag_qwen3b_ceiling. KU accepts a cleaned
JSON file or its parent directory. R6 accepts the T5 parity report and can
compute missing cohorts with a separate frozen 1.5B writer before reader load.
Tiny random weights are for offline CPU smoke checks only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import copy
import gc
import hashlib
import json
from pathlib import Path
import re
from statistics import fmean
from time import perf_counter

import torch
from torch.nn import functional as F

from ..interface import FrozenStreams, Kind, PublicBatch
from ..r6_qwen_adapter import (
    _LIVE, _archive_length, _encode, _encode_sm75_h12, _pair_streams, load_r6_checkpoint,
)
from ..train_eval import _autocast, _commit_sha, _write_json
from .aggregate_t5_matrix import mcnemar
from .datasets import load_longmemeval_ku_items, load_r6_items
from .metrics import score_longmemeval_item
from .open_domain_policy import classify_temporal_role, extract_raw_question
from .run_sota_eval import _load_model
from .sparse_qwen import (
    PrefixLayer, PrefixState, SparseQwenEngine, _Online, build_quest_hiertree, prefix_digest,
)


_SEEDS = (1, 2, 3)
_ROLES = {"current", "previous", "initial", "compare", "ambiguous"}
_R6 = ("r6_retained", "r6_evicted")


def late_start(n_layers: int) -> int:
    return round(0.714 * n_layers)


def load_reader(model_path, device, *, page_size=64, sink_pages=1, local_window=512, seed=1):
    """Load one complete reader. Only the separately loaded writer is truncated."""
    torch.default_generator.manual_seed(seed)
    amp = "none" if str(model_path) == "tiny" else "bf16"
    tokenizer, model = _load_model(model_path, device, amp)
    return SparseQwenEngine(model, tokenizer, page_size=page_size, sink_pages=sink_pages,
                            local_window=local_window)


def _chunk_attention(q, k, v, offset, chunk_size):
    """One KV group and at most chunk_size query rows of causal scores at once."""
    group = q.size(1) // k.size(1)
    out = torch.empty_like(q)
    for start in range(0, q.size(2), chunk_size):
        lo, hi = offset + start, offset + min(start + chunk_size, q.size(2))
        mask = None
        if lo:
            mask = torch.arange(hi, device=q.device) <= torch.arange(lo, hi, device=q.device)[:, None]
        for g in range(k.size(1)):
            heads = slice(g * group, (g + 1) * group)
            rows = slice(start, hi - offset)
            out[:, heads, rows] = F.scaled_dot_product_attention(
                q[:, heads, rows], k[:, g:g+1, :hi].expand(-1, group, -1, -1),
                v[:, g:g+1, :hi].expand(-1, group, -1, -1), attn_mask=mask, is_causal=lo == 0,
            )
    return out


@torch.inference_mode()
def prefill_prefix(engine, prefix_ids, *, excluded_pages=(), prefill_chunk=0, chunk_size=512):
    """Stock prefill bounds SM75 attention at 512 queries and the MLP at 4096 tokens.

    A positive prefill_chunk also tiles QKV projections, residuals and the MLP.
    Each tile sees all earlier visible KV at original RoPE positions, including
    across a removed R6 directive. No model-global attention settings change.
    """
    if chunk_size < 1 or prefill_chunk < 0:
        raise ValueError("invalid query or prefill chunk")
    if not prefill_chunk and chunk_size == 512:
        return engine.prefill_prefix(prefix_ids, excluded_pages)
    start = engine._time()
    ids, pos = engine._inputs(prefix_ids, None)
    p, length = engine.page_size, ids.size(1)
    remote = max(0, length - engine.local_window) // p
    excluded = frozenset(i for i in excluded_pages if 0 <= i < (length + p - 1) // p)
    tokens = pos[0]
    if excluded:
        tokens = tokens[~torch.isin(tokens // p, ids.new_tensor(sorted(excluded)))]
    if not tokens.numel():
        return engine.prefill_prefix(prefix_ids, excluded_pages)
    fixed = tokens[(tokens < engine.sink_pages * p) | (tokens >= remote * p)]
    eligible = ids.new_tensor([i for i in range(engine.sink_pages, remote) if i not in excluded])
    decoder = engine.model.model
    hidden = decoder.embed_tokens(ids.index_select(1, tokens))
    rope = decoder.rotary_emb(hidden, tokens[None])
    layers = []
    width = prefill_chunk or 4096
    for index, layer in enumerate(decoder.layers):
        k = hidden.new_empty(1, engine.kv_heads, tokens.numel(), layer.self_attn.head_dim)
        v = torch.empty_like(k)
        for lo in range(0, tokens.numel(), width):
            hi = min(lo + width, tokens.numel())
            block = hidden[:, lo:hi]
            q, kb, vb = engine._project(layer, block, tuple(t[:, lo:hi] for t in rope))
            k[:, :, lo:hi], v[:, :, lo:hi] = kb, vb
            if index + 1 < len(decoder.layers):
                attended = _chunk_attention(q, k, v, lo, chunk_size)
                hidden[:, lo:hi] = engine._finish(layer, block, attended)
                del attended
            del q, kb, vb
        if excluded:
            shape = (1, engine.kv_heads, length, k.size(-1))
            k = k.new_zeros(shape).index_copy_(2, tokens, k)
            v = v.new_zeros(shape).index_copy_(2, tokens, v)
        pages = k[:, :, :remote * p].unflatten(2, (remote, p)).float()
        lower, upper = torch.aminmax(pages, dim=-2)
        tree = build_quest_hiertree(lower, upper, eligible)
        layers.append(PrefixLayer(k, v, lower, upper, pages.mean(-2), tree))
        del pages
    return PrefixState(layers, length, p, remote, excluded, eligible,
                       tokens if excluded else None, fixed, pos[:, -1:] + 1,
                       (engine._time() - start) * 1000, backend_path="chunked_gqa")


def _evidence_sessions(item, state, allowed):
    """Map half-open KU session spans to distinct, chronologically ordered page sets.

    Drop sink-only spans (before the first eligible remote page), while keeping
    local-window spans past the remote cutoff so they never shift role indices.
    """
    min_remote = min(allowed, default=0)
    sessions = []
    for lo, hi in sorted(getattr(item, "evidence_spans", ())):
        if lo < hi:
            physical = set(range(lo // state.page_size, (hi - 1) // state.page_size + 1))
            if allowed and max(physical) < min_remote:
                continue
            if physical not in sessions:
                sessions.append(physical)
    return sessions, allowed


def _role_plan(sessions, role, allowed=None):
    """Return excluded pages and ranked anchor groups. Target pages win boundary overlaps."""
    if role not in _ROLES:
        raise ValueError("invalid oracle role")
    if len(sessions) < 2:
        return set(), ()
    keep = (lambda pages: pages if allowed is None else pages & allowed)
    if role in ("compare", "ambiguous"):
        groups = tuple(g for g in (keep(sessions[-1]), keep(sessions[0]), keep(sessions[-2])) if g)
        return set(), groups
    target_phys = sessions[{"current": -1, "previous": -2, "initial": 0}[role]]
    target = keep(target_phys)
    all_remote = keep(set().union(*sessions))
    return all_remote - target, ((target,) if target else ())


def _ranked_slates(raw_importance, keep, groups, top_k):
    """Interleave each group's best pages per head, then fill from unblocked SnapKV scores."""
    if top_k < 0:
        raise ValueError("invalid page budget")
    raw = torch.stack(list(raw_importance.values()))
    k = min(top_k, len(keep))

    def ranked(group, count):
        group = torch.tensor(sorted(group), device=raw.device, dtype=torch.long)
        rank = raw.index_select(-1, group).topk(min(count, len(group))).indices
        return group[rank]

    remaining = keep.copy()
    sides = []
    for group in groups:
        pages = remaining & group
        if pages:
            sides.append(ranked(pages, k))
            remaining -= pages
    anchors = [side[..., i:i+1] for i in range(k) for side in sides if i < side.size(-1)][:k]
    selected = torch.cat([*anchors, ranked(remaining, k - len(anchors))], -1)
    return dict(zip(raw_importance, selected.unsqueeze(-2).unbind(0)))


def oracle_slates(raw_importance, eligible_page_ids, latest, earlier, role, top_k=16):
    """Binary evaluator helper. Current reproduces Oold without reserving the latest pages."""
    allowed = set(torch.as_tensor(eligible_page_ids).tolist())
    old, new = allowed & set(earlier), allowed & set(latest)
    if role == "current":
        blocked, groups = old - new, ()
    else:
        blocked, groups = _role_plan([pages for pages in (old, new) if pages], role)
    return _ranked_slates(raw_importance, allowed - blocked, groups, top_k)


def oracle_for_item(prompt, state, item, arm, role, top_k=16):
    """Evaluator only. Oold uses marked turn pages. Role replay uses whole KU sessions."""
    if top_k < 0:
        raise ValueError("invalid page budget")
    allowed = set(state.eligible_page_ids.tolist())
    if arm == "Oold":
        role = "current"
        latest = set(getattr(item, "latest_evidence_pages", ()))
        blocked = allowed.intersection(getattr(item, "earlier_evidence_pages", ())) - latest
        groups = ()
    elif arm == "Orole_replay_k16":
        sessions, _ = _evidence_sessions(item, state, allowed)
        blocked, groups = _role_plan(sessions, role, allowed)
    else:
        raise ValueError("invalid oracle arm")
    keep = allowed - blocked
    stock_cap = min(top_k, len(allowed))
    k_eff = min(top_k, len(keep))
    if not blocked and not groups and prompt.stock_static_pages[0].size(-1) == k_eff:
        static = prompt.stock_static_pages
    else:
        static = _ranked_slates(prompt.raw_importance, keep, groups, top_k)
    detail = dict(oracle_role=role, excluded=sorted(blocked), k_eff=k_eff, short_pool=k_eff < stock_cap,
                  forced_refill_count=0)
    if arm == "Oold":
        detail["oold_short_pool"] = k_eff < stock_cap
    return static, detail


def _slate_stats(engine, state, prompt, static, expected_k=None):
    layers = range(len(state.layers))
    pages = torch.stack([static[i] for i in layers])
    stock = torch.stack([prompt.stock_static_pages[i] for i in layers])
    if expected_k is None:
        expected_k = stock.size(-1)
    if (pages.shape[:-1] != stock.shape[:-1] or pages.size(-1) != expected_k or expected_k > stock.size(-1)
            or pages.shape[1:4] != (1, engine.heads, 1)):
        raise ValueError("SnapKV budget, layer or head mismatch")
    ordered = pages.sort(-1).values
    if ((ordered[..., 1:] == ordered[..., :-1]).any()
            or not torch.isin(pages, state.eligible_page_ids).all()):
        raise ValueError("duplicate or ineligible remote page")
    late = late_start(len(layers))
    if pages.size(-1) < stock.size(-1):
        # Every head's selected set differs when an oracle exhausts its unblocked pool.
        changed_count, changed_frac = len(layers) * engine.heads, 1.
    else:
        changed_count = int((pages != stock).any(-1).sum())
        changed_frac = (ordered[late:] != stock[late:].sort(-1).values).any(-1).float().mean().item()
    return dict(changed_slates=changed_count, changed_slate_vs_S_frac=changed_frac,
                late_layer_union_pages=pages[late:].unique().tolist(), k_eff=pages.size(-1))


def _checked_logits(logits):
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite logits")
    return logits


@torch.inference_mode()
def snap_rollout(engine, state, question_ids, prompt, static, *, replay=False, max_new_tokens=64,
                 expected_k=None):
    """Decode from a private prompt cache, optionally replaying the last query sparsely."""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    stats = _slate_stats(engine, state, prompt, static, expected_k)
    run = _Online(state, engine.heads, "snapkv", stats["k_eff"], None, None, 0, 32,
                  custom_static_pages=static)
    next_pos = state.next_position + len(question_ids)
    if replay:
        run.kv = {i: (k[:, :, :-1], v[:, :, :-1]) for i, (k, v) in prompt.prompt_kv.items()}
        inputs = engine._inputs(question_ids[-1:], None, next_pos - 1)
        logits = engine._forward(run, *inputs, last_only=True)
    else:
        # The online engine extends these views with torch.cat on each step.
        run.kv = dict(prompt.prompt_kv)
        logits = prompt.base_logits
    eos = getattr(engine.model.generation_config, "eos_token_id", None)
    if eos is None:
        eos = getattr(engine.tokenizer, "eos_token_id", None)
    stops = {eos} if isinstance(eos, int) else set(eos or ())
    tokens = []
    for step in range(max_new_tokens):
        if step:
            inputs = engine._inputs(tokens[-1:], None, next_pos + step - 1)
            logits = engine._forward(run, *inputs, last_only=True)
        tokens.append(_checked_logits(logits).argmax(-1).item())
        if tokens[-1] in stops:
            break
    if hasattr(engine.tokenizer, "all_special_ids"):
        text = engine.tokenizer.decode(tokens, skip_special_tokens=True)
    else:
        text = engine.tokenizer.decode([t for t in tokens if t not in stops])
    return dict(text=text, token_ids=tokens, replayed=replay, **stats)


def paired_changes(hits, baseline):
    """Count paired changes on the same examples, in the original loader order."""
    if len(hits) != len(baseline):
        raise ValueError("unmatched examples")
    fix = sum(bool(a) and not b for a, b in zip(hits, baseline))
    loss = sum(bool(b) and not a for a, b in zip(hits, baseline))
    return dict(Fix=fix, Loss=loss, Net=fix - loss, mcnemar_p=mcnemar(fix, loss))


def _generate(engine, state, item, **kwargs):
    # Keep the frozen generation loop and its timing. Only the private view
    # checks each prompt or decode forward before the reader can take argmax.
    reader = copy(engine)

    def checked_forward(*args, **options):
        return _checked_logits(engine._forward(*args, **options))

    reader._forward = checked_forward
    result = reader.generate(state, item.question_ids, **kwargs)
    late = range(late_start(len(state.layers)), len(state.layers))
    union = set().union(*(result.selected_pages_union[i] for i in late))
    return dict(text=result.text, token_ids=result.token_ids, late_layer_union_pages=sorted(union),
                decode_ms_per_tok=result.decode_ms_per_tok, j_rt=result.j_rt)


def _checked_row(state, before, arm, start, **row):
    after = prefix_digest(state)
    if before != after:
        raise RuntimeError(f"{arm} mutated the shared prefix")
    return dict(arm=arm, hash_before=before, hash_after=after,
                backend_path=state.backend_path, arm_wall_sec=perf_counter() - start, **row)


def _ku_rows(engine, state, item, args, roles):
    before = prefix_digest(state)
    q = item.question_ids
    raw_question, _ = extract_raw_question(engine.tokenizer, q)
    role = classify_temporal_role(raw_question) if roles is None else roles[item.question_id]
    if role not in _ROLES:
        raise ValueError(f"invalid role for {item.question_id}")
    prompt = engine.capture_question_pass(state, q, top_k=16, obs_window=32)
    _checked_logits(prompt.base_logits)
    rows = []
    for arm in ("full_kv", "S", "Q", "Oold", "Orole_replay_k16"):
        start = perf_counter()
        oracle = arm.startswith("O")
        if arm in ("full_kv", "Q"):
            row = _generate(engine, state, item, method="full_kv" if arm == "full_kv" else "quest_hiertree",
                            top_k=16, dense_early_layers=2 if arm == "Q" else 0, beam_width=32,
                            max_new_tokens=args.max_new_tokens)
        else:
            static, detail = prompt.stock_static_pages, {}
            if oracle:
                static, detail = oracle_for_item(prompt, state, item, arm, role)
            row = snap_rollout(engine, state, q, prompt, static, replay=arm == "Orole_replay_k16",
                               max_new_tokens=args.max_new_tokens, expected_k=detail.get("k_eff"))
            row.update(detail)
        scores = score_longmemeval_item(row["text"], item.gold_answer, row["late_layer_union_pages"],
                                       item.latest_evidence_pages, item.earlier_evidence_pages)
        rows.append(_checked_row(state, before, arm, start, **row, evaluator_oracle=oracle,
                                 question_id=item.question_id, role=role, scores=scores))
    del prompt
    return rows


def _ku_summary(groups):
    hits = {arm: [row["scores"]["ans_substr_num"] for row in rows] for arm, rows in groups.items()}
    return {arm: dict(
        **{key: fmean(row["scores"][key] for row in rows) for key in rows[0]["scores"]},
        vs_full_kv=paired_changes(hits[arm], hits["full_kv"]),
        vs_S=paired_changes(hits[arm], hits["S"]),
        evaluator_oracle=rows[0]["evaluator_oracle"],
        short_pool_items=sum(row.get("short_pool", False) for row in rows),
    ) for arm, rows in groups.items()}


def _digests(item):
    """Use the exact compact JSON integer representation of the T5 parity report."""
    def sha(ids):
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    return dict(prefix_sha256=sha(item.prefix_ids), question_sha256=sha(item.question_ids))


def _route_index(details):
    routes = {}
    for row in details:
        if row["arm"] != "b1_symtree":
            continue
        key = tuple(row[field] for field in ("benchmark", "length", "pair_id", "world", "seed"))
        if key in routes or row["seed"] not in _SEEDS or type(row["selected_page"]) is not int:
            raise ValueError(f"invalid or duplicate B1 route {key}")
        routes[key] = row
    return routes


def _matched_pages(routes, benchmark, length, item):
    expected = _digests(item)
    pages = {}
    for seed in _SEEDS:
        key = (benchmark, length, item.pair_id, item.world, seed)
        if key not in routes:
            raise ValueError(f"missing B1 route {key} in existing cohort")
        row = routes[key]
        for field, digest in expected.items():
            if row.get(field) != digest:
                raise ValueError(f"B1 route {key} failed {field} verification")
        pages[seed] = row["selected_page"]
    return pages


def _writer_batch(pair, cfg, backbone, device):
    """Build the public R6 streams once per pair. All three seeds share these features.

    Delegate redaction and the exclusive cuts to the frozen adapter. Split even
    short directives and padded questions into single-row backbone forwards.
    """
    def encode(ctx, lex):
        rows = []
        for context, lexical in zip(ctx.split(1), lex.split(1)):
            context, lexical = context.to(device), lexical.to(device)
            if (context.is_cuda and context.size(1) > 512
                    and torch.cuda.get_device_capability(device)[0] < 8):
                h12 = _encode_sm75_h12(context, backbone)
                rows.append(torch.cat((h12, backbone.get_input_embeddings()(lexical)), -1))
            else:
                rows.append(_encode(context, lexical, backbone, None))
        return torch.cat(rows)

    archive = _archive_length(pair.prefix_ids.numel(), cfg, False)
    writer, neutral, excluded, cuts = _pair_streams(pair, cfg, archive, encode, device)
    prompts = [torch.tensor(q) for q in pair.questions]
    ids = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True)
    valid = (torch.arange(ids.size(1))[None] < torch.tensor(list(map(len, prompts)))[:, None]).to(device)
    features = encode(ids, ids).masked_fill(~valid[..., None], 0)
    order = [0] * 4 + [1] * 4 + [2]
    streams = FrozenStreams(writer, neutral, features[order].expand(2, -1, -1, -1),
                            valid[order].expand(2, -1, -1), excluded.expand(2, -1))
    cut = torch.tensor(cuts, device=device).expand(2, -1)
    n = len(order)
    public = PublicBatch(
        tokens=None, frozen=streams, cut=cut, valid=torch.ones_like(cut, dtype=torch.bool),
        goal_id=torch.zeros_like(cut), preference=torch.full((2, n, 3), 1/3, device=device),
        group_id=torch.arange(n, device=device).expand(2, -1),
        budget=torch.tensor([1., float(cfg.page)], device=device).expand(2, n, -1),
        archive_end=torch.full((2,), archive, device=device),
    )
    public.check_shapes()
    return public


def _live_pages(checkpoint, public, device, amp):
    executor, frontend, _, _ = checkpoint
    with _autocast(device, amp):
        query, pages, _ = frontend(public)
        result = executor.forward_preencoded(public, query, pages, return_trace=True)
    trace = result.route
    chosen = trace.valid & trace.chosen & (trace.kind == Kind.LEAF)
    return trace.ids.masked_fill(~chosen, -1).amax((-1, -2))[:, _LIVE].tolist()


def _r6_items(tokenizer, benchmark, length, args):
    return load_r6_items(tokenizer, length, split="test", n_pairs=args.n_pairs, seed=args.seed,
                         evicted=benchmark == "r6_evicted", prompt_mode="raw")


def _compute_routes(missing, args, device):
    """Only CPU dictionaries escape this scope, before the 3B model is loaded."""
    from ..r6_qwen_adapter import _load_qwen

    if not args.r6_1p5b_model_path or not args.ckpts_dir:
        raise ValueError(f"missing R6 cohorts {missing}, supply --r6-1p5b-model-path and --ckpts-dir")
    # The frozen loader deletes model.layers[13:] before moving its backbone.
    tokenizer, backbone = _load_qwen(args.r6_1p5b_model_path, device)
    if len(backbone.layers) != 13:
        raise ValueError("the R6 writer must stop at decoder block 12")
    amp = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "none"}[backbone.dtype]
    checkpoints = {}
    for seed in _SEEDS:
        path = args.ckpts_dir / f"b1_symtree_s{seed}" / "ckpt.pt"
        checkpoint = load_r6_checkpoint(path, device)
        _, frontend, cfg, meta = checkpoint
        if (meta["seed"] != seed or meta["arm"] != "b1_symtree"
                or meta["frozen_frontend"] != "kvbind_hier"
                or meta["input_dim"] != backbone.config.hidden_size
                or (cfg.page, cfg.local_window, cfg.top_pages) != (64, 512, 1)):
            raise ValueError(f"incompatible B1 checkpoint {path}")
        frontend.grad_checkpoint = False
        checkpoints[seed] = checkpoint

    details = []
    total = len(missing) * args.n_pairs
    for benchmark, length in missing:
        items = _r6_items(tokenizer, benchmark, length, args)
        for i in range(0, len(items), 2):
            public = _writer_batch(items[i].raw_r6_pair, cfg, backbone, device)
            for seed, checkpoint in checkpoints.items():
                pages = _live_pages(checkpoint, public, device, amp)
                for item in items[i:i+2]:
                    details.append(dict(benchmark=benchmark, length=length, arm="b1_symtree",
                                        pair_id=item.pair_id, world=item.world, seed=seed,
                                        selected_page=pages[item.world], **_digests(item)))
            del public
            _progress(len(details) // (2 * len(_SEEDS)), total, "writer_pair", **_peak(device))
    _write_json(args.output_dir / "computed_r6_routes.json",
                dict(details=details, amp=amp, model_path=str(args.r6_1p5b_model_path),
                     ckpts_dir=str(args.ckpts_dir), split="test", seed=args.seed, prompt_mode="raw"))
    return _route_index(details)


def _prepare_routes(args, device):
    routes = {}
    if args.routes_json:
        report = json.loads(args.routes_json.read_text(encoding="utf-8"))
        if report.get("seed", args.seed) != args.seed or report.get("split", "test") != "test":
            raise ValueError("route dataset seed or split mismatch")
        routes = _route_index(report["details"])
    available = {key[:2] for key in routes}
    missing = [(b, n) for b in args.r6_benchmarks for n in args.lengths if (b, n) not in available]
    if missing:
        routes.update(_compute_routes(missing, args, device))
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return routes


def _r6_rows(engine, state, item, pages, args):
    before = prefix_digest(state)
    rows = []
    eligible = set(state.eligible_page_ids.tolist())
    arms = [("full_kv", None, None), ("oracle_page", None, item.gold_page)]
    arms += [(f"b1_symtree_s{seed}", seed, page) for seed, page in pages.items()]
    for arm, seed, page in arms:
        start = perf_counter()
        if page is not None and page != -1 and page not in eligible:
            raise ValueError(f"{arm} requested ineligible R6 page {page}")
        forced = None if page is None else ([] if page == -1 else [page])
        row = _generate(engine, state, item, method="full_kv" if page is None else "forced_pages",
                        top_k=1, forced_pages=forced, dense_early_layers=0,
                        max_new_tokens=args.max_new_tokens)
        if forced is not None and row["late_layer_union_pages"] != forced:
            raise RuntimeError("R6 replay diverged from the selected page")
        match = re.search(r"(?<![0-9])([0-9]{4})(?![0-9])", row["text"])
        code = match[1] if match else None
        rows.append(_checked_row(
            state, before, arm, start, **row, pair_id=item.pair_id, world=item.world,
            evaluator_oracle=arm == "oracle_page", seed=seed, selected_page=page,
            forced_pages=forced, excluded_pages=sorted(state.excluded_pages), gold_page=item.gold_page,
            route_correct=page == item.gold_page if page is not None else None,
            code=code, exact_4digit=code == item.gold_answer, stale_copy=code == item.stale_answer,
        ))
    return rows


def _r6_summary(groups):
    """Dense attention has no single-page route and gets a null paired_route."""
    result = {}
    for arm, rows in groups.items():
        pairs = defaultdict(dict)
        for row in rows:
            pair = pairs[row["pair_id"]]
            if row["world"] in pair:
                raise ValueError("duplicate R6 world")
            pair[row["world"]] = row
        if any(set(pair) != {0, 1} for pair in pairs.values()):
            raise ValueError("incomplete R6 pairs")

        def paired(key):
            return fmean(pair[0][key] and pair[1][key] for pair in pairs.values())

        result[arm] = dict(
            n_pairs=len(pairs), paired_route=None if arm == "full_kv" else paired("route_correct"),
            paired_generation=paired("exact_4digit"), mean_generation=fmean(r["exact_4digit"] for r in rows),
            stale_copy_rate=fmean(r["stale_copy"] for r in rows),
            evaluator_oracle=rows[0]["evaluator_oracle"],
        )
    return result


def _peak(device):
    if device.type != "cuda":
        return dict(peak_vram_mb=0., peak_reserved_mb=0.)
    return dict(peak_vram_mb=torch.cuda.max_memory_allocated(device) / 2**20,
                peak_reserved_mb=torch.cuda.max_memory_reserved(device) / 2**20)


def _progress(current, total, unit, **extra):
    print("SCHEDULEURM_PROGRESS", json.dumps(dict(current=current, total=total, unit=unit, **extra)),
          flush=True)


def _cohorts(args, tokenizer):
    for length in args.lengths:
        if args.suite == "ku":
            path = args.data_path
            if path.is_dir():
                path = path / "longmemeval_s_cleaned.json"
            skipped = []
            items = load_longmemeval_ku_items(path, tokenizer, length, max_items=args.max_items,
                                              skipped=skipped, prompt_mode="chat")
            yield "longmemeval_ku", length, items, skipped
        else:
            for benchmark in args.r6_benchmarks:
                yield benchmark, length, _r6_items(tokenizer, benchmark, length, args), []


@torch.inference_mode()
def _run(args):
    start = perf_counter()
    device = torch.device(args.device)
    if device.type == "cuda":
        device = torch.device("cuda", device.index or 0)
        torch.cuda.set_device(device)
        props = torch.cuda.get_device_properties(device)
        fraction = min(0.92, args.max_vram_gb * 2**30 / props.total_memory)
        torch.cuda.set_per_process_memory_fraction(fraction, device)
        torch.cuda.reset_peak_memory_stats(device)
    elif str(args.model_path) == "tiny":
        torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ku = args.suite == "ku"
    roles = json.loads(args.roles_json.read_text(encoding="utf-8")) if args.roles_json else None
    routes = {} if ku else _prepare_routes(args, device)
    engine = load_reader(args.model_path, device, seed=args.seed)
    n_layers = len(engine.model.model.layers)
    shape = (n_layers, engine.model.config.hidden_size, engine.heads, engine.kv_heads)
    tiny = str(args.model_path) == "tiny"
    if not tiny and (shape != (36, 2048, 16, 2) or engine.model.dtype != torch.bfloat16):
        raise ValueError(f"expected the BF16 36-layer 3B reader, got {shape} in {engine.model.dtype}")

    jobs = list(_cohorts(args, engine.tokenizer))
    if any(not items for _, _, items, _ in jobs):
        raise ValueError("empty evaluation cohort")
    total = sum(len(items) for _, _, items, _ in jobs)
    current = 0
    peaks = _peak(device)
    cohorts = []
    with (args.output_dir / "items.jsonl").open("w", encoding="utf-8") as stream:
        for benchmark, length, items, skipped in jobs:
            tick = perf_counter()
            groups = defaultdict(list)
            for item in items:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                begin = perf_counter()
                pages = None if ku else _matched_pages(routes, benchmark, length, item)
                state = prefill_prefix(engine, item.prefix_ids, excluded_pages=() if ku else item.excluded_pages,
                                       prefill_chunk=args.prefill_chunk, chunk_size=args.chunk_size)
                rows = (_ku_rows(engine, state, item, args, roles) if ku
                        else _r6_rows(engine, state, item, pages, args))
                del state
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                peak = _peak(device)
                peaks = {key: max(peaks[key], peak[key]) for key in peaks}
                common = dict(benchmark=benchmark, length=length, prefix_len=len(item.prefix_ids),
                              wall_sec=perf_counter() - begin, **_digests(item), **peak)
                for row in rows:
                    row.update(common)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    groups[row["arm"]].append(row)
                stream.flush()
                current += 1
                _progress(current, total, "item", benchmark=benchmark, length=length,
                          chunk_size=args.chunk_size, prefill_chunk=args.prefill_chunk, **peak)
            cohorts.append(dict(
                benchmark=benchmark, length=length, n_items=len(items), skipped_question_ids=skipped,
                arms=_ku_summary(groups) if ku else _r6_summary(groups),
                role_counts=dict(Counter(r["role"] for r in groups["S"])) if ku else None,
                peak_vram_mb=max(r["peak_vram_mb"] for r in groups["full_kv"]),
                peak_reserved_mb=max(r["peak_reserved_mb"] for r in groups["full_kv"]),
                wall_sec=perf_counter() - tick,
            ))
    summary = dict(
        suite=args.suite, seed=args.seed, split=None if ku else "test", prompt_mode="chat" if ku else "raw",
        model_path=str(args.model_path), commit_sha=_commit_sha(), device=str(device),
        dtype=str(engine.model.dtype), num_hidden_layers=n_layers, hidden_size=shape[1],
        num_attention_heads=engine.heads, num_key_value_heads=engine.kv_heads, late_start=late_start(n_layers),
        top_k=16 if ku else 1, page_size=64, local_window=512, sink_pages=1, dense_early_layers=0,
        quest_dense_early_layers=2 if ku else None, quest_beam=32 if ku else None, obs_window=32,
        roles_json=str(args.roles_json) if args.roles_json else None,
        routes_json=str(args.routes_json) if args.routes_json else None,
        max_vram_gb=args.max_vram_gb, chunk_size=args.chunk_size, prefill_chunk=args.prefill_chunk,
        max_new_tokens=args.max_new_tokens, canary=tiny or args.max_items is not None,
        n_items=current, cohorts=cohorts, wall_sec=perf_counter() - start, **peaks,
    )
    _write_json(args.output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("ku", "r6"), required=True)
    parser.add_argument("--model-path", type=Path, required=True, help="local 3B directory or tiny")
    parser.add_argument("--device", help="defaults to cpu for tiny, cuda for the full model")
    parser.add_argument("--data-path", type=Path, help="KU JSON file or its directory")
    parser.add_argument("--output-dir", "--runs-dir", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+")
    parser.add_argument("--max-items", type=int, help="canary limit per cohort, counted in pairs for R6")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--roles-json", type=Path, help="optional KU question ID to role mapping")
    parser.add_argument("--routes-json", type=Path, help="R6 parity report with token digests")
    parser.add_argument("--r6-benchmarks", nargs="+", choices=_R6, default=_R6)
    parser.add_argument("--r6-1p5b-model-path", type=Path)
    parser.add_argument("--ckpts-dir", type=Path, help="directory containing b1_symtree_s{1,2,3}/ckpt.pt")
    parser.add_argument("--n-pairs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-vram-gb", type=float, default=10.2, help="allocator limit in GiB")
    parser.add_argument("--chunk-size", type=int, default=512, help="SM75 attention query tile")
    parser.add_argument("--prefill-chunk", type=int, default=0, help="optional projection and MLP tile")
    args = parser.parse_args(argv)
    ku = args.suite == "ku"
    if ku and args.data_path is None:
        parser.error("--suite ku requires --data-path")
    args.device = args.device or ("cpu" if str(args.model_path) == "tiny" else "cuda")
    args.lengths = args.lengths or ([8192, 16384] if ku else [16384])
    if args.max_new_tokens is None:
        args.max_new_tokens = 64 if ku else 12
    if (args.prefill_chunk < 0 or not args.max_vram_gb > 0
            or min(*args.lengths, args.chunk_size, args.max_new_tokens, args.n_pairs) < 1
            or args.max_items is not None and args.max_items < 1):
        parser.error("invalid sequence size, item count, memory limit or chunk size")
    if len(set(args.lengths)) != len(args.lengths) or len(set(args.r6_benchmarks)) != len(args.r6_benchmarks):
        parser.error("duplicate cohort")
    if args.max_items:
        args.n_pairs = min(args.n_pairs, args.max_items)
    return _run(args)


if __name__ == "__main__":
    main()
