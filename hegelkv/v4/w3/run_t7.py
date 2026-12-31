"""Track 7 batch-one reader, routing and integrated serving experiments.

Run with python -m hegelkv.v4.w3.run_t7. Dry runs describe the plan only.
Model paths are local. The explicit 'tiny' model is for CPU integration checks.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from importlib import import_module
import json
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.sota_bench import datasets, metrics
from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine, _causal_prefill
from hegelkv.v4.track2_recompress import _QuestionSelector
from hegelkv.v4.w3.contracts import Route, Trace, assert_finite_json, hash_int_seq
from hegelkv.v4.w3 import runtime as rt


CROSSED = ("A", "B_static", "C", "D", "X", "Y")
SERVING = ("raw_archive", "warm_hybrid", "native_full_kv", "retrieved_text_contiguous_prefill",
           "sink_heavy_hitter_eviction", "b_static_packed")
STATE_CONTROLS = ("native_state", "swapped_state", "stateless_control")
SERVING_ROUTERS = ("semantic", "lexical", "idf_lexical", "hybrid_idf")
ROUTER_ARMS = ("legacy_quest_hiertree", "R0_quest_hiertree", "legacy_snapkv", "R0_snapkv",
               "R1_lexical", "R1_idf_lexical", "R1_hybrid_idf", "R1_semantic",
               "R2_fixed_8", "R2_fixed_16", "R2_fixed_32", "R2_adaptive", "R2_shuffled")
DEFAULT_ROUTER_ARMS = tuple(a for a in ROUTER_ARMS if a not in ("R1_idf_lexical", "R1_hybrid_idf"))
LENGTHS = (16384, 32768, 65536, 131072, 262144)
SUITES = ("r6_evicted", "r6_retained", "longmemeval_ku", "nolima")
STAGES = ("3.1_crossed", "3.1_diag256", "3.2_replay", "3.2_router", "3.4_serving")
SELECTORS = ("quest_hiertree", "snapkv")


def _serving_arms(args, suite):
    available = SERVING + (STATE_CONTROLS if args.stateful_evicted_control and suite == "r6_evicted" else ())
    if args.serving_arms is None:
        return available
    requested = set(args.serving_arms)
    arms = tuple(a for a in available if a in requested)
    if not arms:
        raise ValueError(f"no requested serving arms available for {suite}")
    return arms


def require_siblings(*names):
    modules, missing = [], []
    for name in names:
        path = f"hegelkv.v4.w3.{name}"
        try:
            modules.append(import_module(path))
        except ModuleNotFoundError as exc:
            if exc.name != path:
                raise ImportError(f"{path} requires missing dependency {exc.name}") from exc
            missing.append(path)
    if missing:
        raise ImportError("Track 7 requires Wave 3 sibling module(s) " + ", ".join(missing))
    return modules


def dumps_finite(data):
    assert_finite_json(data)
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--model-tag")
    p.add_argument("--suite", choices=(*SUITES, "all"), default="r6_evicted")
    p.add_argument("--eval-lens", nargs="+", help="space- or comma-separated token budgets")
    p.add_argument("--eval-pairs", type=int, help="R6 pairs or public items (0 for all KU)")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--page-cap", type=int, default=16)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, help="default 401 for serving and diagnostics, 1 for Wave 2 cohorts")
    p.add_argument("--output-json", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--include-g64", action="store_true", help="also cross G64_G64 and P_G64")
    p.add_argument("--include-tail-swap", action="store_true",
                   help="cross original and rebuilt remote/tail KV on R6 crossed and replay runs")
    p.add_argument("--stateful-evicted-control", action="store_true",
                   help="add paired causal binding controls to R6 evicted serving")
    p.add_argument("--serving-router", choices=SERVING_ROUTERS, default="semantic")
    p.add_argument("--serving-arms", nargs="+", choices=SERVING + STATE_CONTROLS, default=None,
                   help="optional subset of serving arms")
    p.add_argument("--router-arms", nargs="+", choices=ROUTER_ARMS, default=None,
                   help="optional subset of 3.2_router arms")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--eviction-chunk-size", type=int, default=64,
                   help="streaming chunk size for sink_heavy_hitter_eviction")
    p.add_argument("--decode-backend", choices=("sdpa", "triton"), default="sdpa",
                   help="warm hybrid single-token attention")
    p.add_argument("--layer-boundary", type=int, default=0,
                   help="warm suffix boundary, 0 uses exact pre-RoPE layer-0 KV")
    p.add_argument("--scout-checkpoint", type=Path, help="frozen scout state_dict from synthetic training")
    p.add_argument("--budget-dev-pairs", type=int, default=192, help="synthetic development pairs for R2")
    args = p.parse_args(argv)
    if args.serving_arms is not None:
        requested = set(args.serving_arms)
        args.serving_arms = [a for a in SERVING + STATE_CONTROLS if a in requested]
    if args.seed is None:
        args.seed = 401 if args.stage in ("3.4_serving", "3.1_diag256") else 1
    defaults = {"3.4_serving": LENGTHS, "3.1_diag256": (4096,)}
    try:
        args.eval_lens = ([int(x) for s in args.eval_lens for x in s.split(",")] if args.eval_lens
                          else list(defaults.get(args.stage, (16384,))))
    except ValueError:
        p.error("invalid --eval-lens")
    if min(args.eval_lens) < 1 or len(set(args.eval_lens)) != len(args.eval_lens):
        p.error("lengths must be positive and unique")
    if not 0 <= args.page_cap <= 32 or args.top_k < 0 or args.layer_boundary < 0:
        p.error("invalid page budget or layer boundary")
    if args.include_tail_swap and (args.stage not in ("3.1_crossed", "3.2_replay")
                                   or args.suite not in ("r6_retained", "r6_evicted", "all")):
        p.error("--include-tail-swap requires an R6 crossed or replay run")
    if args.stateful_evicted_control and (
            args.stage != "3.4_serving" or args.suite not in ("r6_evicted", "all")
            or min(args.top_k, args.page_cap) < 1):
        p.error("--stateful-evicted-control requires r6_evicted serving with at least one remote page")
    if args.warmup < 0 or min(args.repetitions, args.budget_dev_pairs, args.eviction_chunk_size) < 1:
        p.error("invalid trial counts")
    if args.eval_pairs is not None and (args.eval_pairs < 0 or
                                       (args.eval_pairs == 0 and args.suite != "longmemeval_ku")):
        p.error("use positive --eval-pairs or 0 for all KU")
    if not args.dry_run and not args.model_path:
        p.error("real execution requires --model-path")
    return args


def _visible(n, excluded, p=64):
    start, spans = 0, []
    for page in sorted(excluded):
        if not 0 <= page * p < n:
            raise ValueError("excluded page outside archive")
        if start < page * p:
            spans.append((start, page * p))
        start = min((page + 1) * p, n)
    if start < n:
        spans.append((start, n))
    return tuple(spans)


@dataclass
class Case:
    suite: str
    length: int
    number: int
    item: object
    control: bool = False

    def __post_init__(self):
        self.ids = self.item.prefix_ids
        self.question = self.item.unrelated_question_ids if self.control else self.item.question_ids
        self.excluded = sorted(getattr(self.item, "excluded_pages", ()))
        self.spans = _visible(len(self.ids), self.excluded)
        self.prefix_hash = hash_int_seq(self.ids)
        self.question_hash = hash_int_seq(self.question)
        self.version = self.prefix_hash + "/" + hash_int_seq(self.excluded)
        self.cohort_id = f"{self.suite}/{self.length}/{self.number}" + ("/control" if self.control else "")
        self.eligible = tuple(p for p in range(1, max(0, len(self.ids) - 512) // 64)
                              if p not in self.excluded)

    def archive(self, authorized_state=None):
        return rt.RawArchiveStore(self.ids, visible_spans=self.spans, prefix_version=self.version,
                                  authorized_state=authorized_state)

    def retention(self, tokenizer, indices):
        """Join evaluator annotations to actual physical survivors only after generation."""
        item = self.item
        positions = ()
        if isinstance(item, datasets.R6EvalItem):
            page = item.unrelated_page if self.control else item.gold_page
            answer = item.unrelated_answer if self.control else item.gold_answer
            pages = {page}
            # A packed page may contain two records. Only the matching four digits count.
            starts = [i for i in item.raw_r6_pair.payload_positions.tolist()
                      if i // 64 == page and tokenizer.decode(self.ids[i:i + 4]) == answer]
            if len(starts) == 1:
                positions = range(starts[0], starts[0] + 4)
        elif isinstance(item, datasets.LongMemEvalItem):
            pages = item.latest_evidence_pages | item.earlier_evidence_pages
        elif isinstance(item, datasets.NoLiMaItem):
            pages = item.gold_needle_pages
        else:
            return {}
        return rt.retention_recall(indices, pages, prefix_len=len(self.ids), answer_positions=positions)

    def score(self, text, tokens, pages):
        item = self.item
        if isinstance(item, datasets.R6EvalItem):
            answer = item.unrelated_answer if self.control else item.gold_answer
            page = item.unrelated_page if self.control else item.gold_page
            return dict(pair_id=item.pair_id, world=item.world, control=self.control,
                        **metrics.score_r6_item(text, tokens, answer, None if self.control else item.stale_answer,
                                                {i: [pages] for i in range(20, 28)}, page,
                                                None if self.control else item.stale_page))
        if isinstance(item, datasets.LongMemEvalItem):
            return dict(question_id=item.question_id, **metrics.score_longmemeval_item(
                text, item.gold_answer, pages, item.latest_evidence_pages, item.earlier_evidence_pages))
        if isinstance(item, datasets.NoLiMaItem):
            return dict(exp_id=item.exp_id, test_id=item.test_id, book_idx=item.book_idx, depth=item.depth,
                        question_type=item.question_type, **metrics.score_nolima_item(
                            text, item.gold_answers, pages, item.gold_needle_pages))
        return {}


def _layout_info(layout, n_question, n_answer):
    last = layout.query_start_read_pos + n_question + max(0, n_answer - 1) - 1
    first = layout.read_positions[0] if layout.read_positions else layout.query_start_read_pos
    return dict(survivor_hash=layout.survivor_hash, write_layout_hash=layout.write_layout_hash,
                read_layout_hash=layout.read_layout_hash, prefix_version=layout.prefix_version,
                compact_prefix_len=len(layout.packed_token_ids), max_abs_pos=max(
                    last, layout.write_positions[-1] if layout.write_positions else 0),
                max_rel_pos=max(last - first, layout.write_positions[-1] - layout.write_positions[0]
                                if layout.write_positions else 0), layout_name=layout.layout_name)


@torch.inference_mode()
def _preflight_qwen(model, device, dtype):
    """Exercise the Qwen2.5 APIs used by the packed reader before starting a cohort."""
    if device.type == "cuda" and dtype == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError(f"{device} does not support BF16. Use --dtype fp16 or --dtype fp32.")
    config, decoder = model.config, model.model
    heads = getattr(config, "num_attention_heads", None) or 0
    kv_heads = getattr(config, "num_key_value_heads", None) or 0
    if min(heads, kv_heads) < 1 or heads % kv_heads:
        raise RuntimeError("Qwen2.5 requires num_attention_heads divisible by num_key_value_heads. "
                           "Check the checkpoint config.")
    for i, layer in enumerate(decoder.layers):
        if not getattr(getattr(layer, "self_attn", None), "head_dim", None):
            raise RuntimeError(f"Qwen2.5 layer {i} lacks self_attn.head_dim. Upgrade Transformers.")
    try:
        pos = torch.zeros((1, 1), dtype=torch.long, device=device)
        cos, sin = decoder.rotary_emb(decoder.embed_tokens(pos), pos)
        if cos.shape != sin.shape or cos.shape != (1, 1, decoder.layers[0].self_attn.head_dim):
            raise ValueError("unexpected rotary dimensions")
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("Qwen2.5 requires decoder.rotary_emb(x, position_ids) returning cos and sin. "
                           "Upgrade Transformers and check the checkpoint.") from exc


class Job:
    def __init__(self, args):
        from hegelkv.sota_bench.run_sota_eval import _load_model
        from hegelkv.train_eval import _commit_sha

        self.args = args
        self.sha = _commit_sha() or "unknown"
        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        if str(args.model_path) == "tiny" and device.type == "cpu":
            torch.set_num_threads(1)
        tokenizer, model = _load_model(args.model_path, device, "none" if args.dtype == "fp32" else args.dtype)
        _preflight_qwen(model, device, args.dtype)
        self.engine = SparseQwenEngine(model, tokenizer)
        self.limit = rt._limit(self.engine)
        self.tag = args.model_tag or str(args.model_path)
        self.model_bytes = rt.tensor_bytes(list(model.parameters()))
        eos = getattr(model.generation_config, "eos_token_id", None)
        self.stops = [eos] if isinstance(eos, int) else eos or [tokenizer.eos_token_id]
        self.rows, self.audit = [], []

    def _load(self, suite, length, audit):
        from hegelkv.v4.run_track2 import _items

        args, tokenizer = self.args, self.engine.tokenizer
        if args.stage == "3.4_serving":
            # Generate the native 32K control with room for the prompt and decode.
            # Never crop a supplied prefix or alter a generated record.
            if suite.startswith("r6"):
                capture = args.stateful_evicted_control and suite == "r6_evicted"
                audit["directive_state"] = "stateless_control" if suite == "r6_evicted" else "retained"
                if capture:
                    controls = tuple(a for a in _serving_arms(args, suite) if a in STATE_CONTROLS)
                    audit.update(directive_state="paired_controls", state_arms=controls,
                                 state_timing="one-time capture before post-eviction serving trials")
                return datasets.load_r6_items(tokenizer, length - 128 if length == 32768 else length,
                                              n_pairs=args.eval_pairs or 128, seed=args.seed,
                                              evicted=suite == "r6_evicted" and not capture)
            if suite == "longmemeval_ku":
                path = args.data_dir
                if path.is_dir():
                    path = path / "longmemeval_s_cleaned.json"
                rows = [r for r in json.loads(path.read_text(encoding="utf-8"))
                        if r["question_type"] == "knowledge-update"]
                packed = rt.pack_ku_chronological_blind(rows[:args.eval_pairs or None], tokenizer,
                                                       length - 128 if length == 32768 else length)
                audit.update(packing="chronological_blind", skipped_question_ids=packed.skipped_question_ids,
                             lost_evidence_question_ids=packed.lost_evidence_question_ids)
                return packed.items
        if suite == "longmemeval_ku":
            audit["packing"] = "legacy_evidence_preserving"
        return _items(args, tokenizer, suite, length, audit["skipped_question_ids"])

    def cohorts(self):
        for suite in SUITES if self.args.suite == "all" else [self.args.suite]:
            for length in self.args.eval_lens:
                audit = dict(suite=suite, length=length, skipped_question_ids=[], lost_evidence_question_ids=[])
                self.audit.append(audit)
                try:
                    items = self._load(suite, length, audit)
                    if not items:
                        raise ValueError("no evaluable items")
                    audit["n_items"] = len(items)
                except (ValueError, OSError, RuntimeError, MemoryError) as exc:
                    audit.update(status=rt.failure_status(exc), error=str(exc))
                    if self.args.stage != "3.4_serving":
                        raise
                    for arm in _serving_arms(self.args, suite):
                        self.rows.append(dict(suite=suite, length=length, branch=arm,
                                              status=audit["status"], error=str(exc), scope="cohort"))
                    continue
                yield [Case(suite, length, i, item) for i, item in enumerate(items)]

    def record(self, case, branch, *, result=None, route=None, info=None, timings=None, counts=None,
               status="ok", error=None, peak_cpu=None, peak_gpu=None, **extra):
        tokens = (result or {}).get("token_ids", [])
        text = self.engine.tokenizer.decode(tokens, skip_special_tokens=True)
        pages = list(route.chronological_pages()) if route else []
        info = info or dict(prefix_version=case.version, survivor_hash=None, write_layout_hash=None,
                            read_layout_hash=None, compact_prefix_len=None, max_abs_pos=None, max_rel_pos=None)
        if route:
            info = dict(info, route_hash=route.route_hash)
        hashes = dict(prefix_hash=case.prefix_hash, question_hash=case.question_hash,
                      **{k: v for k, v in info.items() if k.endswith("_hash") and v is not None})
        counts = dict(counts or {})
        if route:
            counts.setdefault("index_bytes", route.index_bytes)
        if peak_cpu is None:
            peak_cpu = rt.process_peak_cpu_mb()
        if peak_gpu is None:
            device = self.engine.device
            peak_gpu = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.
        trace = Trace(case.cohort_id, branch, self.sha, self.tag, str(self.engine.model.dtype),
                      self.args.seed, route.k if route else 0, hashes=hashes, answer_tokens=tuple(tokens),
                      text=text, stop_reason=(result or {}).get("stop_reason", status),
                      route_diag=asdict(route) if route else {}, byte_counts=dict(
                          model_bytes=self.model_bytes, **counts), timings_ms=timings or {},
                      peak_vram_mb=peak_gpu, peak_cpu_mb=peak_cpu, error=error).to_dict()
        trace.update(suite=case.suite, length=case.length, prefix_len=len(case.ids),
                     process_peak_cpu_mb=peak_cpu,
                     question_len=len(case.question), prefix_hash=case.prefix_hash,
                     question_hash=case.question_hash, excluded_pages=case.excluded,
                     status=status, token_ids=tokens, forced_pages=pages, late_layer_union_pages=pages,
                     **info, **extra)
        if tokens:
            trace["late_layer_union_pages"] = info.get("observed_pages", pages)
            trace.update(case.score(text, tokens, trace["late_layer_union_pages"]))
            if branch == "sink_heavy_hitter_eviction" and "gold_page_recall_late" in trace:
                trace["gold_page_recall_late"] = trace["full_page_recall"]
        assert_finite_json(trace)
        self.rows.append(trace)
        return trace


def _legacy(engine, state, question, method, args):
    """Wave 2 final-query Counter vote, retaining rank for the immutable Route."""
    selector = _QuestionSelector(state, engine.heads, method, args.top_k, None, None, None, 32)
    ids, pos = engine._inputs(question, None, state.next_position)
    engine._forward(selector, ids, pos, last_only=True)
    votes = Counter(p for p in torch.cat([r.flatten() for r in selector.last.values()]).tolist() if p >= 0)
    ranked = sorted(votes, key=lambda p: (-votes[p], p))[:args.page_cap]
    return Route.from_raw(ranked, k=args.page_cap, scores=[votes[p] for p in ranked],
                          selector_name=method, charged_physical_reads=len(ranked))


def _freeze(route, eligible):
    """Serialize once before the arm loop. Replay only this manifest."""
    if not set(route.chronological_pages()).issubset(eligible):
        raise ValueError("route contains an ineligible page")
    data = json.loads(dumps_finite(asdict(route)))
    for key in ("ranked_page_ids", "valid_mask", "scores"):
        data[key] = tuple(data[key])
    return Route(**data)


def _donor_excluding(engine, case, boundaries):
    """Delete before attention, restoring only address slots for physical gathers."""
    archive = case.archive()
    physical = archive._indices([(0, len(case.ids))])
    ids, pos = engine._inputs([case.ids[i] for i in physical], physical)
    decoder = engine.model.model
    hidden = decoder.embed_tokens(ids)
    rope = decoder.rotary_emb(hidden, pos)
    kv, states = [], {}

    def restore(t, axis):
        shape = list(t.shape)
        shape[axis] = len(case.ids)
        return t.new_zeros(shape).index_copy_(axis, pos[0], t)

    for i, layer in enumerate(decoder.layers):
        if i in boundaries:
            states[i] = restore(hidden, 1)
        q, k, v = engine._project(layer, hidden, rope)
        kv.append((restore(k, 2), restore(v, 2)))
        if i + 1 < len(decoder.layers):
            hidden = engine._finish(layer, hidden, _causal_prefill(q, k, v))
    return dict(kv=kv, prefix_ids=tuple(archive.public_ids()), hidden_states=states)


def _read(job, case, geometry, replay, route, variants, donor=None, *, tail_swap=False, **extra):
    """All interventions consume the same ranked manifest, IDs and original cut."""
    engine = job.engine
    route = _freeze(route, case.eligible)
    tail = len(case.ids) - max(0, len(case.ids) - engine.local_window) // 64 * 64
    indices = geometry.build_survivor_indices(len(case.ids), route.chronological_pages(),
                                              sink_tokens=64, local_window=tail,
                                              excluded_pages=case.excluded)
    tokens = tuple(case.ids[i] for i in indices)
    generation = 12 if case.suite.startswith("r6") else 32
    physical = {}

    def decode(branch, bundle, start, **sources):
        layout = bundle["layout"]
        reader = rt.PackedReader(engine, layout, bundle["kv"])
        result = reader.decode(case.question, max_new_tokens=generation, stop_token_ids=job.stops)
        elapsed = (engine._time() - start) * 1000
        info = _layout_info(layout, len(case.question), len(result["token_ids"]))
        info.update(case.retention(engine.tokenizer, indices))
        timings = dict(bundle["timings_ms"], route_ms=route.route_ms, reader_ms=elapsed,
                       charged_ms=route.route_ms + elapsed)
        if donor is not None and bundle.get("layer_boundary"):
            bundle["byte_counts"].update(donor_kv_bytes=rt.tensor_bytes(donor["kv"]),
                                         stored_h_b_bytes=rt.tensor_bytes(donor["hidden_states"]))
        job.record(case, branch, result=result, route=route, info=info, timings=timings,
                   counts=bundle["byte_counts"], layer_boundary=bundle.get("layer_boundary"),
                   **sources, **extra)

    for branch, name, boundary in variants:
        start = engine._time()
        layout = geometry.build_layout(name, indices, tokens, len(case.ids), prefix_version=case.version,
                                       accepted_context_limit=job.limit, n_online=len(case.question) + generation)
        rt._check_limit(layout, len(case.question) + generation, job.limit)
        bundle = replay.reconstruct_prefix_kv(engine.model, layout, layer_boundary=boundary, donor_state=donor)
        if tail_swap and branch in ("A", "C"):
            physical[branch] = bundle
        decode(branch, bundle, start)

    if tail_swap:
        # Index masks in packed order. Leave the sink original in every cell.
        pages = set(route.chronological_pages())
        remote_mask = [i // 64 in pages for i in indices]
        tail_mask = [i >= len(case.ids) - tail for i in indices]
        start = engine._time()
        swaps = replay.swap_remote_tail_kv(physical["A"], physical["C"], remote_mask, tail_mask)
        shared_ms = (engine._time() - start) * 1000
        for (r, t), swap in swaps.items():
            remote = "rebuilt" if r == "C" else "orig"
            local = "rebuilt" if t == "C" else "orig"
            swap["timings_ms"] = dict(shared_swap_ms=shared_ms)
            swap["byte_counts"] = dict(packed_kv_bytes=rt.tensor_bytes(swap["kv"]))
            decode(f"swap_{remote}_{local}", swap, engine._time(), remote_source=remote, tail_source=local)


def _reader_stages(job, geometry, replay, partial=False):
    engine, args = job.engine, job.args
    depth = len(engine.model.model.layers)
    boundaries = (depth // 2, 3 * depth // 4) if partial else ()
    policies = CROSSED + (("G64_G64", "P_G64") if args.include_g64 else ())
    variants = ([(name, name, 0) for name in ("A", "C")] +
                [(f"suffix_{b}", "C", b) for b in boundaries] if partial else
                [(name, name, 0) for name in policies])
    for cases in job.cohorts():
        for case in cases:
            if len(case.ids) > job.limit:
                raise rt.UnsupportedPosition("physical donor exceeds the reader position limit")
            r6 = case.suite.startswith("r6")
            state = None
            if not r6:
                state = engine.prefill_prefix(case.ids, case.excluded)
            if case.excluded:
                donor = _donor_excluding(engine, case, boundaries)
            elif state is not None and not boundaries:
                donor = dict(kv=[(layer.k, layer.v) for layer in state.layers],
                             prefix_ids=case.ids, hidden_states={})
            else:
                donor = replay.capture_donor_state(engine.model, case.ids, capture_boundaries=boundaries)
            donor.setdefault("model_revision", replay._revision(engine.model))
            for example in ([case, replace(case, control=True)] if r6 else [case]):
                for method in (("oracle_page",) if r6 else SELECTORS):
                    start = engine._time()
                    if r6:
                        # Diagnostic injection is confined to the reader-only experiment.
                        page = example.item.unrelated_page if example.control else example.item.gold_page
                        route = Route.from_raw([page], k=1, selector_name=method, charged_physical_reads=1)
                    else:
                        route = _legacy(engine, state, example.question, method, args)
                    route = replace(route, route_ms=(engine._time() - start) * 1000)
                    _read(job, example, geometry, replay, route, variants, donor, selector=method,
                          tail_swap=r6 and args.include_tail_swap)
            del donor, state


def stage_crossed(args):
    geometry, replay = require_siblings("layout", "replay")
    job = Job(args)
    with torch.inference_mode():
        _reader_stages(job, geometry, replay)
    return job


def stage_replay(args):
    geometry, replay = require_siblings("layout", "replay")
    job = Job(args)
    with torch.inference_mode():
        _reader_stages(job, geometry, replay, partial=True)
    return job


def _scout(job, scout, *, train_adapter: bool = True):
    """Build the scout and load or train its adapter only for semantic routing."""
    model = scout.SemanticPageScout(job.engine.model.model.embed_tokens)
    if not train_adapter:
        return model.eval().requires_grad_(False)
    path = job.args.scout_checkpoint
    if path:
        model.load_state_dict(torch.load(path, map_location=job.engine.device, weights_only=True))
    else:
        scenes = scout.build_synthetic_scout_data(2688, seed=job.args.seed)["train"]
        scout.train_scout_adapter(model, scenes, steps=200, device=job.engine.device)
    return model.eval().requires_grad_(False)


def _scout_route(scout, model, router, case, index, k):
    """Dispatch the same single-stage selectors for routing and serving."""
    if router == "semantic":
        return model.route(case.question, index, case.eligible, top_k=k)
    if router == "lexical":
        return scout.route_lexical_only(case.question, index, case.eligible, top_k=k)
    if router == "idf_lexical":
        return scout.route_idf_lexical(case.question, index, case.eligible, top_k=k)
    if router == "hybrid_idf":
        return scout.route_hybrid_idf(case.question, index, case.eligible, model, top_k=k)
    raise ValueError(f"unknown scout router {router!r}")


def _coverage(budget, scan, index):
    orders = budget.nested_coverage_routes(scan.shortlist, scan.subqueries, index.page_vectors,
                                          weights=scan.weights, index_bytes=scan.index_bytes,
                                          proposal_scores=scan.scores)
    features = budget.budget_features(orders, index.page_vectors, lexical_scores=scan.lexical_scores)
    return orders, features


def _calibrate(job, model, budget):
    """Fit only on retained, synthetic dev archives and actual greedy answers."""
    engine, args = job.engine, job.args
    timings = {k: [] for k in (8, 16, 32)}
    features, outcomes = [], []
    items = datasets.load_r6_items(engine.tokenizer, 4096, split="dev", n_pairs=args.budget_dev_pairs,
                                   seed=args.seed + 1000003, evicted=False)
    for i, item in enumerate(items):
        case = Case("r6_retained", 4096, i, item)
        archive = case.archive()
        index = archive.build_index(model)
        orders, x = _coverage(budget, model.scan(case.question, index, case.eligible), index)
        row = {}
        for k, order in orders.items():
            start = engine._time()
            reader = archive.refill(engine, order.chronological_pages(), n_online=len(case.question) + 12,
                                    name="C")
            result = reader.decode(case.question, max_new_tokens=12, stop_token_ids=job.stops)
            timings[k].append((engine._time() - start) * 1000)
            tokens = result["token_ids"]
            text = engine.tokenizer.decode(tokens, skip_special_tokens=True)
            row[k] = int(case.score(text, tokens, order.chronological_pages())["exact_4digit"])
        features.append(x)
        outcomes.append(row)
    costs = {k: median(times) for k, times in timings.items()}
    controller = budget.AdaptiveBudgetController(times=costs)
    cost = controller.calibrate_lambda(features, outcomes, target_mean_k=16.)
    job.audit.append(dict(calibration="synthetic_r6_retained_dev", examples=len(items),
                          seed=args.seed + 1000003, cost_lambda=cost, measured_ms=costs))
    return controller


def _shuffled_budgets(budget, cases, ks, seed):
    lengths = [len(c.ids) for c in cases]
    shuffled = budget.shuffled_budget_control(ks, lengths, seed=seed)
    if Counter(zip(lengths, ks)) != Counter(zip(lengths, shuffled)):
        raise ValueError("shuffled controller changed the within-length budget histogram")
    return shuffled


def _legacy_routes(job, case, vote, active):
    engine, args = job.engine, job.args
    if len(case.ids) + len(case.question) > job.limit:
        raise rt.UnsupportedPosition("legacy routing requires a native physical question")
    state = engine.prefill_prefix(case.ids, case.excluded)
    routes = {}
    for method in SELECTORS:
        legacy, r0 = "legacy_" + method, "R0_" + method
        if legacy in active:
            start = engine._time()
            old = _legacy(engine, state, case.question, method, args)
            routes[legacy] = replace(old, route_ms=(engine._time() - start) * 1000)
        if r0 in active:
            start = engine._time()
            gpu = vote.route_question_gpu(engine, state, case.question, method=method,
                                          top_k=args.top_k, page_cap=args.page_cap)
            routes[r0] = replace(gpu, route_ms=(engine._time() - start) * 1000)
        if legacy in routes and r0 in routes:
            old, gpu = routes[legacy], routes[r0]
            if (old.ranked_page_ids, old.valid_mask) != (gpu.ranked_page_ids, gpu.valid_mask):
                raise ValueError(f"R0 route parity failure on {case.cohort_id}/{method}")
    return routes, state.prefill_ms


def _router_selection(args):
    active = set(DEFAULT_ROUTER_ARMS if args.router_arms is None else args.router_arms)
    need_r2 = any(a.startswith("R2_") for a in active)
    return active, need_r2


def _router_cohort(job, cases, geometry, replay, vote, scout, budget, model, controller):
    engine, args = job.engine, job.args
    active, need_r2 = _router_selection(args)
    need_legacy = any(a.startswith(("legacy_", "R0_")) for a in active)
    need_index = need_r2 or any(a.startswith("R1_") for a in active)
    k = min(args.top_k, args.page_cap)
    plans, chosen_ks, shuffle_orders = [], [], []
    for case in cases:
        routes, prefill_ms = _legacy_routes(job, case, vote, active) if need_legacy else ({}, 0.)
        if not need_index:
            plans.append((routes, prefill_ms, 0.))
            continue
        archive = case.archive()
        start = engine._time()
        index = archive.build_index(model)
        index_ms = (engine._time() - start) * 1000
        for router in ("lexical", "idf_lexical", "hybrid_idf"):
            arm = "R1_" + router
            if arm in active:
                start = engine._time()
                route = _scout_route(scout, model, router, case, index, k)
                routes[arm] = replace(route, route_ms=(engine._time() - start) * 1000)
        # Share one semantic scan and charge its time to each dependent route.
        if "R1_semantic" in active or need_r2:
            start = engine._time()
            scan = model.scan(case.question, index, case.eligible)
            if "R1_semantic" in active:
                semantic = scan.route(k)
                routes["R1_semantic"] = replace(semantic, route_ms=(engine._time() - start) * 1000)
        if need_r2:
            orders, features = _coverage(budget, scan, index)
            if "R2_adaptive" in active or "R2_shuffled" in active:
                chosen = controller.choose_budget(features)
            elapsed = (engine._time() - start) * 1000
            orders = {size: replace(v, route_ms=elapsed) for size, v in orders.items()}
            for size, route in orders.items():
                arm = f"R2_fixed_{size}"
                if arm in active:
                    routes[arm] = route
            if "R2_adaptive" in active:
                routes["R2_adaptive"] = orders[chosen]
            if "R2_shuffled" in active:
                chosen_ks.append(chosen)
                shuffle_orders.append(orders)
        plans.append((routes, prefill_ms, index_ms))

    if "R2_shuffled" in active:
        shuffled = _shuffled_budgets(budget, cases, chosen_ks, args.seed)
        for (routes, _, _), orders, size in zip(plans, shuffle_orders, shuffled, strict=True):
            routes["R2_shuffled"] = orders[size]
    for case, (routes, prefill_ms, index_ms) in zip(cases, plans, strict=True):
        for arm in ROUTER_ARMS:
            if arm not in active:
                continue
            paired = arm.startswith("R0_") and "legacy_" + arm.removeprefix("R0_") in active
            _read(job, case, geometry, replay, routes[arm], [(arm, "C", 0)],
                  selector=arm, ingest_ms=prefill_ms if arm.startswith(("legacy_", "R0_")) else index_ms,
                  route_parity=True if paired else None)


def stage_router(args):
    geometry, replay, vote, scout, budget = require_siblings("layout", "replay", "vote", "scout", "budget")
    job = Job(args)
    active, need_r2 = _router_selection(args)
    need_semantic = need_r2 or "R1_semantic" in active or "R1_hybrid_idf" in active
    model = _scout(job, scout, train_adapter=need_semantic)
    with torch.inference_mode():
        controller = _calibrate(job, model, budget) if need_r2 else None
        for cases in job.cohorts():
            _router_cohort(job, cases, geometry, replay, vote, scout, budget, model, controller)
    return job


class _DiagnosticAttention(rt._PackedOnline):
    """Capture final-question distributions. Evidence is joined after forward."""

    def __init__(self, reader, n):
        super().__init__(reader, n)
        self.distributions = []

    def attend(self, i, q, k, v):
        out = super().attend(i, q, k, v)
        keys = self.kv[i][0]
        scores = rt._group_matmul(q[:, :, -1:].float(), keys.float().mT) * q.size(-1) ** -0.5
        self.distributions.append(scores.softmax(-1)[0, :, 0, :self.prefix].mean(0))
        return out


def stage_diag256(args):
    geometry, replay = require_siblings("layout", "replay")
    job = Job(args)
    engine = job.engine
    with torch.inference_mode():
        for length in args.eval_lens:
            scenes = replay.generate_diag256_scenes(seed=args.seed, seq_len=length)
            cells = Counter((s["complete"], s["similarity"]) for s in scenes)
            if len(cells) != 4 or set(cells.values()) != {64}:
                raise ValueError("unbalanced diagnostic cohort")
            if len({len(s["physical_indices"]) for s in scenes}) != 1:
                raise ValueError("unmatched diagnostic survivor counts")
            for i, scene in enumerate(scenes):
                case = Case("diag256", length, i, SimpleNamespace(**scene))
                physical = scene["physical_indices"]
                route = Route.from_raw(scene["selected_pages"], k=len(scene["selected_pages"]),
                                       selector_name="diagnostic_injection")
                base = geometry.build_layout("C", physical, case.ids, length, prefix_version=case.version,
                                             accepted_context_limit=job.limit)
                layouts = {"C": base, "D": geometry.build_layout(
                    "D", physical, case.ids, length, prefix_version=case.version,
                    accepted_context_limit=job.limit)}
                for name, (positions, cut) in {
                    "permute_internal": replay.permute_internal_gaps(physical, length, seed=args.seed + i),
                    "compress_tail": replay.compress_remote_to_tail_gap(physical, length, scene["tail_start"]),
                }.items():
                    layouts[name] = replace(base, write_positions=positions, read_positions=positions,
                                            query_start_write_pos=cut, query_start_read_pos=cut,
                                            write_layout_hash="", read_layout_hash="")
                for arm, layout in layouts.items():
                    rt._check_limit(layout, len(case.question) + 1, job.limit)
                    start = engine._time()
                    bundle = replay.reconstruct_prefix_kv(engine.model, layout)
                    reader = rt.PackedReader(engine, layout, bundle["kv"])
                    run = _DiagnosticAttention(reader, len(case.question))
                    ids, pos = engine._inputs(case.question, None, layout.query_start_read_pos)
                    logits = engine._forward(run, ids, pos, last_only=True)[0, 0].float()
                    token = logits.argmax().item()
                    elapsed = (engine._time() - start) * 1000
                    gold, = scene["answer_ids"]
                    foil, = scene["foil_ids"]
                    evidence = set(scene["evidence_indices"])
                    mask = [p in evidence for p in physical]
                    mass = torch.stack(run.distributions).mean(0)[mask].sum().item()
                    job.record(case, arm, result=dict(token_ids=[token], stop_reason="length"),
                               route=route, info=_layout_info(layout, len(case.question), 1),
                               timings=dict(bundle["timings_ms"], reader_ms=elapsed),
                               counts=bundle["byte_counts"], scene_id=scene["scene_id"],
                               complete=scene["complete"], similarity=scene["similarity"],
                               exact=token == gold, teacher_forced_margin=(logits[gold] - logits[foil]).item(),
                               evidence_attention_mass=mass)
    return job


def _capture_and_evict(tokenizer, case):
    """Read the visible update at its causal cut, retaining only the approved binding."""
    from hegelkv.sota_bench.run_t5_matrix import _UPDATE

    item = case.item
    if case.excluded:
        raise ValueError("R6 state capture requires a visible directive")
    start = item.directive_page * 64
    before = perf_counter()
    bindings = _UPDATE.findall(tokenizer.decode(case.ids[start:start + 64]))
    if len(bindings) != 1:
        raise ValueError("expected one visible R6 update")
    state = torch.tensor(list(json.dumps(bindings[0]).encode()), dtype=torch.uint8, device="cpu")
    capture_ms = (perf_counter() - before) * 1000

    # Match the ordinary evicted fixture, removing even the unused page contents.
    ids = case.ids.copy()
    ids[start:start + 64] = item.raw_r6_pair.neutral_page.tolist()
    evicted = replace(item, prefix_ids=ids, excluded_pages={item.directive_page})
    return replace(case, item=evicted), (state, capture_ms)


def _binding_route(tokenizer, archive, question, eligible):
    """One-page R6 positive control. Resolve public headings with the optional update."""
    from hegelkv.sota_bench.run_t5_matrix import _BINDING, _ENTITY

    project, = _ENTITY.findall(tokenizer.decode(question))
    ids = archive.public_ids()
    registry, directory = {}, {}
    for page in eligible:
        text = tokenizer.decode(ids[page * 64:(page + 1) * 64])
        registry.update(_BINDING.findall(text))
        for key in re.findall(r"\bVault (\w+) -> ", text):
            if key in directory:
                raise ValueError("ambiguous R6 record heading")
            directory[key] = page
    if archive.authorized_state is not None:
        entity, vault = json.loads(bytes(archive.authorized_state.tolist()))
        registry[entity] = vault
    if registry.get(project) not in directory:
        raise ValueError("R6 binding has no eligible record")
    return Route.from_raw([directory[registry[project]]], k=1, selector_name="r6_binding",
                          charged_physical_reads=1)


def _serve_evicted_pairs(job, cases, model, scout_oom):
    """Pair by explicit identity. Only the captured binding crosses between worlds."""
    pairs = defaultdict(dict)
    for case in cases:
        worlds = pairs[case.item.pair_id]
        if case.item.world in worlds:
            raise ValueError("duplicate R6 world")
        worlds[case.item.world] = case
    t_pairs = perf_counter()
    for p_idx, worlds in enumerate(pairs.values(), 1):
        if set(worlds) != {0, 1}:
            raise ValueError("missing paired R6 world")
        evicted = {w: _capture_and_evict(job.engine.tokenizer, case) for w, case in worlds.items()}
        if len({(c.version, c.question_hash) for c, _ in evicted.values()}) != 1:
            raise ValueError("R6 worlds differ after eviction")
        controls = {}
        for w, (case, native) in evicted.items():
            states = dict(native_state=native, swapped_state=evicted[1 - w][1], stateless_control=(None, 0.))
            controls[w] = _serve_case(job, case, model, scout_oom, states)
        print(f"[serving] suite={cases[0].suite} L={cases[0].length} pair={p_idx}/{len(pairs)} elapsed={perf_counter()-t_pairs:.1f}s", flush=True)
        visible = {row["visible_token_hash"] for rows in controls.values() for row in rows.values()}
        if len(visible) > 1:
            raise ValueError("R6 interventions changed visible tokens")
        if all(len(rows) == len(STATE_CONTROLS) for rows in controls.values()):
            a, b = controls[0], controls[1]
            if (a["native_state"]["route_hash"] == b["native_state"]["route_hash"]
                    or a["stateless_control"]["route_hash"] != b["stateless_control"]["route_hash"]
                    or any(controls[w]["swapped_state"]["route_hash"] !=
                           controls[1 - w]["native_state"]["route_hash"] for w in controls)):
                raise ValueError("R6 state swap did not switch paired routes")


def _serving_factory(job, case, model, arm, authorized_state=None):
    """Charge each baseline for exactly the state it needs, starting on host."""
    from hegelkv.v4.w3 import scout

    args, engine = job.args, job.engine
    n_online = len(case.question) + 32
    k = min(args.top_k, args.page_cap)

    def ingest():
        archive = case.archive(authorized_state)
        prepared = warm = index = None
        if arm == "native_full_kv":
            prepared = rt.native_full_kv(engine, archive, n_online=n_online)
        elif arm == "sink_heavy_hitter_eviction":
            budget = 64 + len(case.ids) - max(0, len(case.ids) - 512) // 64 * 64 + 64 * min(k, len(case.eligible))
            prepared = rt.sink_heavy_hitter_eviction(
                engine, archive, budget=min(budget, len(case.ids)), sink_tokens=min(64, len(case.ids)),
                n_online=n_online, chunk_size=args.eviction_chunk_size)
        elif arm not in STATE_CONTROLS:
            if arm == "b_static_packed":
                prepared = rt.native_full_kv(engine, archive, n_online=0)
            index = archive.build_index(model)
            if arm == "warm_hybrid":
                warm = rt.WarmHybridKVStore(job.tag, device=engine.device, layer_boundary=args.layer_boundary)
                warm.ingest(engine, archive)

        def query(on_token):
            reader, route = prepared, None
            if index is not None or arm in STATE_CONTROLS:
                start = engine._time()
                if arm in STATE_CONTROLS:
                    route = _binding_route(engine.tokenizer, archive, case.question, case.eligible)
                else:
                    route = _scout_route(scout, model, args.serving_router, case, index, k)
                route = replace(route, route_ms=(engine._time() - start) * 1000)
                pages = route.chronological_pages()
                if not set(pages).issubset(case.eligible):
                    raise ValueError("serving route includes forbidden pages")
                if arm == "raw_archive" or arm in STATE_CONTROLS:
                    reader = archive.refill(engine, pages, n_online=n_online)
                elif arm == "warm_hybrid":
                    reader = warm.refill(engine, pages, n_online=n_online, decode_backend=args.decode_backend)
                elif arm == "retrieved_text_contiguous_prefill":
                    reader = rt.retrieved_text_contiguous_prefill(engine, archive, pages, n_online=n_online)
                elif arm == "b_static_packed":
                    reader = rt.b_static_packed(engine, archive, pages, n_online=n_online, donor=prepared)
            natural = on_token is None
            result = reader.decode(case.question, max_new_tokens=12 if natural and case.suite.startswith("r6") else 32,
                                   stop_token_ids=job.stops if natural else (), on_token=on_token)
            counts = archive.byte_counts()
            counts.update(packed_kv_bytes=rt.tensor_bytes(reader.kv), h2d_bytes=0)
            if index is not None:
                counts["scout_bytes"] = (0 if args.serving_router in ("lexical", "idf_lexical")
                                         else rt.tensor_bytes(list(model.parameters())))
            if arm == "b_static_packed":
                counts["donor_kv_bytes"] = rt.tensor_bytes(prepared.kv)
            stats = warm.stats() if warm else {}
            counts.update({key: val for key, val in stats.items() if key.endswith("_bytes")})
            info = _layout_info(reader.layout, len(case.question), len(result["token_ids"]))
            if arm in STATE_CONTROLS:
                info["visible_token_hash"] = hash_int_seq(
                    [v for lo, hi in archive.visible_spans for v in archive.token_ids[lo:hi].tolist()])
                info["authorized_state_hash"] = (hash_int_seq(authorized_state.tolist())
                                                 if authorized_state is not None else None)
            if natural:
                info.update(case.retention(engine.tokenizer, reader.layout.physical_token_indices))
            if route is None:
                observed = {i // 64 for i in reader.layout.physical_token_indices}
                info["observed_pages"] = sorted(observed.intersection(case.eligible))
            return dict(**result, info=info, route=asdict(route) if route else None, byte_counts=counts,
                        cache={key: val for key, val in stats.items() if not key.endswith("_bytes")})

        return query

    return ingest


def _serve_case(job, case, model, scout_oom=None, states=None):
    args = job.args
    arms = {}
    for arm in _serving_arms(args, case.suite):
        if arm in STATE_CONTROLS:
            arms[arm] = _serving_factory(job, case, model, arm, states[arm][0])
        elif scout_oom and arm not in ("native_full_kv", "sink_heavy_hitter_eviction"):
            job.record(case, arm, status="OOM", error=scout_oom, scope="scout_setup")
        else:
            arms[arm] = _serving_factory(job, case, model, arm)
    reusable = ("sink_heavy_hitter_eviction", "native_full_kv")
    last_query = {}
    bench_arms = {}
    for arm, factory in arms.items():
        if arm in reusable:
            def _wrapped(f=factory, a=arm):
                q = f()
                last_query[a] = q
                return q
            bench_arms[arm] = _wrapped
        else:
            bench_arms[arm] = factory
    results = rt.benchmark_serving_request(bench_arms, device=args.device, warmup=args.warmup,
                                           repetitions=args.repetitions, seed=args.seed + case.number)
    controls = {}
    for arm, summary in results.items():
        samples = summary["samples"]
        status, failures = summary["status"], summary["failures"]
        quality = None
        if samples:
            # Accuracy uses natural EOS and a fresh request. Never score a fixed-length timing run.
            try:
                quality = last_query[arm](None) if arm in last_query else arms[arm]()(None)
            except (MemoryError, ValueError, RuntimeError) as exc:
                status = rt.failure_status(exc)
                failures.append(dict(status=status, error=str(exc), trial="quality"))
        output = quality or (samples[0] if samples else {})
        route = Route(**output["route"]) if output.get("route") else None
        timings = summary["timings_ms"]
        if arm in STATE_CONTROLS:
            timings["state_capture_ms"] = states[arm][1]
        if route:
            timings["route_ms"] = route.route_ms
        row = job.record(
            case, arm, status=status, error=failures[0]["error"] if failures else None,
            result=quality, route=route, info=output.get("info"), counts=output.get("byte_counts"),
            timings=timings, cache=output.get("cache"), failures=failures, samples=samples,
            peak_gpu=max((s["peak_vram_mb"] for s in samples), default=None),
            peak_cpu=max((s["process_peak_cpu_mb"] for s in samples), default=None),
            p50=summary["p50"], p95=summary["p95"], amortized_ms=summary.get("amortized_ms"),
            h2d_scope="KV and residual page payloads",
            layer_boundary=args.layer_boundary if arm == "warm_hybrid" else None,
            decode_backend=args.decode_backend if arm == "warm_hybrid" else "sdpa")
        if arm in STATE_CONTROLS and output:
            if any(s["info"]["visible_token_hash"] != row["visible_token_hash"] for s in samples):
                raise ValueError("R6 serving trial changed visible tokens")
            controls[arm] = row
    return controls


def stage_serving(args):
    scout, = require_siblings("scout")
    try:
        job = Job(args)
    except (RuntimeError, MemoryError) as exc:
        if rt.failure_status(exc) != "OOM":
            raise
        suites = SUITES if args.suite == "all" else [args.suite]
        rows = [dict(scope="model_load", suite=suite, length=length, branch=arm,
                     status="OOM", error=str(exc))
                for suite in suites for length in args.eval_lens for arm in _serving_arms(args, suite)]
        return SimpleNamespace(rows=rows, audit=[], limit=None)
    scout_oom = None
    try:
        need_adapter = args.serving_router in ("semantic", "hybrid_idf")
        model = _scout(job, scout, train_adapter=need_adapter)
    except (RuntimeError, MemoryError) as exc:
        if rt.failure_status(exc) != "OOM":
            raise
        model, scout_oom = None, f"scout setup failed: {exc}"
    with torch.inference_mode():
        for cases in job.cohorts():
            t_cohort = perf_counter()
            if args.stateful_evicted_control and cases[0].suite == "r6_evicted":
                print(f"[serving] suite={cases[0].suite} L={cases[0].length} pairs={len(cases)//2} (stateful)", flush=True)
                _serve_evicted_pairs(job, cases, model, scout_oom)
            else:
                for idx, case in enumerate(cases, 1):
                    _serve_case(job, case, model, scout_oom)
                    print(f"[serving] suite={case.suite} L={case.length} item={idx}/{len(cases)} elapsed={perf_counter()-t_cohort:.1f}s", flush=True)
    return job


def _serving_summary(rows):
    """Pool observed trials across prompts. Keep failure counts beside each distribution."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["suite"], row["length"], row["branch"]].append(row)
    summaries = []
    for (suite, length, arm), group in groups.items():
        samples = [s["timings_ms"] for row in group for s in row.get("samples", ())]
        summary = dict(suite=suite, length=length, branch=arm, trials=len(samples),
                       statuses=dict(Counter(row["status"] for row in group)),
                       failures=sum(len(row.get("failures", ())) for row in group))
        if samples:
            for label, q in (("p50", .50), ("p95", .95)):
                summary[label] = {key: rt._percentile([s[key] for s in samples], q) for key in samples[0]}
        summaries.append(summary)
    return summaries


def main(argv=None):
    args = parse_args(argv)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = dict(config=config, rows=[], audit=[])
    if args.dry_run:
        report["status"] = "dry_run"
    else:
        runners = dict(zip(STAGES, (stage_crossed, stage_diag256, stage_replay, stage_router, stage_serving)))
        start = perf_counter()
        job = runners[args.stage](args)
        report.update(rows=job.rows, audit=job.audit, sequential_ms=(perf_counter() - start) * 1000,
                      cpu_peak_scope="process-wide ru_maxrss high-water mark in MiB",
                      reader_limit=job.limit, status="ok" if all(row["status"] == "ok" for row in job.rows)
                      else "partial")
        if args.stage == "3.4_serving":
            report["serving_summary"] = _serving_summary(job.rows)
    payload = dumps_finite(report)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
