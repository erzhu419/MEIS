"""Path C. Launch one serving arm per process with python -m hegelkv.v4.w4.run_path_c.

Geometry freezes the entire IDF panel before the first decode. The serving
panel and the separate, nested shared-archive workload never supply answers
to a selector. All latencies are synchronized batch-one wall times.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
from time import perf_counter
from uuid import uuid4

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from hegelkv.sota_bench import datasets
from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
from hegelkv.v4.w3 import runtime as rt, scout
from hegelkv.v4.w3.run_t7 import Case, _legacy, _preflight_qwen
from hegelkv.v4.w4 import contracts as w4
from hegelkv.v4.w4.layout import (
    GEOMETRY_ARMS, build_geometry_layout, compute_stratification, run_geometry_arm_pair_check,
)
from hegelkv.v4.w4.perf import (
    LocalBlockRepresentativeRouter, amortized_latency_ms, pooled_percentiles, sample_host_ram_bytes,
)

SERVING_ARMS = (
    "native_full_kv", "legacy_snapkv", "legacy_quest_hiertree", "sink_heavy_hitter_eviction",
    "local_block_layer2_adapt", "idf_D", "idf_Gsafe", "semantic_Gsafe", "b_static_packed",
)
DONOR_ARMS = ("fresh", "full_context_donor", "4k_segment_donor")
Q_VALUES = (1, 8, 32)
K = 16
BOUNDARY = 18


class _Unsupported(ValueError):
    """An unavailable experiment, distinct from a reader position overflow."""


_REQUEST_FAILURES = (_Unsupported, rt.UnsupportedPosition, MemoryError, torch.OutOfMemoryError)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mode", choices=("geometry", "serving", "suffix_donor"), required=True)
    parser.add_argument("--arm", action="append", choices=SERVING_ARMS + DONOR_ARMS)
    parser.add_argument("--suite", choices=("r6_retained", "nolima", "longmemeval_ku"),
                        default="r6_retained")
    parser.add_argument("--ku-policy", default="oldest_first", choices=(
        "oldest_first", "newest_complete_chronological", "full_authorized_history", "fixed_pack"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--bge-path", type=Path)
    parser.add_argument("--eval-len", type=int)
    parser.add_argument("--eval-pairs", type=int, help="R6 pairs, public items, or 0 for all KU")
    parser.add_argument("--seed", type=int, default=511)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timing-prompts", type=int, default=32)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.set_defaults(top_k=K, page_cap=K, halo=16)
    args = parser.parse_args(argv)
    if args.arm and len(args.arm) != 1:
        parser.error("use exactly one --arm per process")
    args.arm = args.arm[0] if args.arm else None
    if args.mode == "serving" and args.arm not in SERVING_ARMS:
        parser.error("--mode serving requires exactly one serving --arm")
    if args.mode == "geometry" and (args.arm or args.suite != "r6_retained"):
        parser.error("geometry runs the full factorial on r6_retained")
    if args.mode == "suffix_donor" and args.arm and args.arm not in DONOR_ARMS:
        parser.error("suffix_donor accepts only fresh, full_context_donor or 4k_segment_donor")
    args.arms = (args.arm,) if args.arm else (
        GEOMETRY_ARMS if args.mode == "geometry" else DONOR_ARMS)
    args.eval_lens = ((args.eval_len,) if args.eval_len is not None else
                      (16384, 65536) if args.mode == "geometry" else (16384,))
    if args.eval_pairs is None:
        args.eval_pairs = {"r6_retained": 128, "nolima": 100, "longmemeval_ku": 0}[args.suite]
    if (args.warmup < 0 or min(*args.eval_lens, args.timing_prompts, args.repetitions) < 1
            or args.eval_pairs < int(args.suite != "longmemeval_ku")):
        parser.error("invalid length, panel size or trial count")
    if args.arm == "sink_heavy_hitter_eviction" and args.eval_lens[0] >= 262144:
        args.timing_prompts = min(args.timing_prompts, 8)
        args.repetitions = 1
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if not args.dtype:
        args.dtype = "bf16" if torch.device(args.device).type == "cuda" else "fp32"
    if not args.dry_run and not args.model_path:
        parser.error("provide a local --model-path or tiny")
    return args


def _json(data):
    w4.assert_finite_json(data)
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _write_new(path, data):
    payload = _json(data)
    if path is None:
        print(payload)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as out:
            out.write(payload + "\n")


def _panel(args, tokenizer, length):
    audit = {"length": length}
    path = args.data_dir
    if args.suite == "r6_retained":
        items = datasets.load_r6_items(tokenizer, length, n_pairs=args.eval_pairs,
                                       seed=args.seed, evicted=False)
    elif args.suite == "nolima":
        split = "stress_64k" if length == 65536 else "fresh_confirm"
        items, meta = w4.load_nolima_w4_panel(
            path / "nolima" if (path / "nolima").is_dir() else path, tokenizer,
            split=split, seq_len=length, n_items=args.eval_pairs, seed=args.seed, prompt_mode="chat")
        audit.update(meta)
    else:
        if path.is_dir():
            path = path / "longmemeval_s_cleaned.json"
        audit["ku_policy"] = args.ku_policy
        kwargs = dict(seq_len=length, max_items=args.eval_pairs or None, prompt_mode="chat")
        if args.ku_policy == "fixed_pack":
            audit["skipped_question_ids"] = []
            items = w4.load_ku_fixed_pack_items(path, tokenizer, **kwargs,
                                                skipped=audit["skipped_question_ids"])
        else:
            items = w4.load_ku_w4_items(path, tokenizer, **kwargs, policy=args.ku_policy)
    if not items:
        raise ValueError("empty Path C panel")
    cases = [Case(args.suite, length, i, item) for i, item in enumerate(items)]
    audit.update(n_items=len(cases), cohort_hash=w4.prompt_hash(
        "".join(c.prefix_hash + c.question_hash for c in cases)))
    return cases, audit


def _locked_prompts(cases, count):
    """Evenly spaced pair midpoints, alternating worlds before taking a second world."""
    def spaced(n, k):
        return [(2 * i + 1) * n // (2 * k) for i in range(k)]

    count = min(len(cases), count)
    if count == 8 and len(cases) >= 32:
        # Nested 262K subsample. Alternate between the two central slots of
        # each group of four to retain both worlds in an otherwise regular grid.
        panel = _locked_prompts(cases, 32)
        return [panel[4 * i + 1 + i % 2] for i in range(8)]
    if cases[0].suite != "r6_retained":
        return [cases[i] for i in spaced(len(cases), count)]
    n = len(cases) // 2
    pairs = spaced(n, min(n, count))
    result = [cases[2 * p + (i % 2)] for i, p in enumerate(pairs)]
    result.extend(cases[2 * p + 1 - p % 2] for p in spaced(n, count - len(result)))
    return result


def _ranked(route):
    return tuple(p for p, valid in zip(route.ranked_page_ids, route.valid_mask) if valid)


def _idf_index(ids, engine):
    """W3 binary postings, accumulated in deterministic token order on CPU."""
    tokens = torch.as_tensor(ids, dtype=torch.long, device="cpu")
    n = (len(ids) + 63) // 64
    keys = torch.unique(tokens * n + torch.arange(len(ids), device=tokens.device) // 64)
    return scout.ScoutIndex(tokens.new_empty((n, 0)), (keys // n).int(), (keys % n).int(),
                            engine.model.config.vocab_size, (len(ids) + 15) // 16)


def _route_fields(ranked, reads, indices):
    return dict(ranked_proposal_ids=tuple(ranked), physical_read_ids=tuple(reads),
                survivor_hash=w4.survivor_hash(indices),
                route_hash_rope_indep=w4.paired_route_hash_rope_independent(ranked, reads, indices))


def _selected_reads(case, indices):
    return tuple(sorted({i // 64 for i in indices}.intersection(case.eligible)))


def _usage(engine, **counts):
    peak = torch.cuda.max_memory_allocated(engine.device) if engine.device.type == "cuda" else 0
    return w4.W4ByteAccounting(host_ram_bytes=sample_host_ram_bytes(), peak_device_bytes=peak,
                               **counts)


def _reset_peak(engine):
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
        torch.cuda.reset_peak_memory_stats(engine.device)


def _quality(case, tokenizer, result, layout):
    text = tokenizer.decode(result["token_ids"], skip_special_tokens=True)
    # Token-level eviction can retain a single token of a page. Only complete
    # pages count as delivered evidence. Touched and answer recall stay separate.
    kept = Counter(i // 64 for i in layout.physical_token_indices)
    pages = sorted(p for p, n in kept.items() if n == min(64, len(case.ids) - 64 * p))
    metrics = case.score(text, result["token_ids"], pages)
    metrics.update(case.retention(tokenizer, layout.physical_token_indices))
    if case.suite == "longmemeval_ku":
        for key in ("policy", "evidence_cohort", "total_sessions", "kept_sessions",
                    "total_evidence_sessions", "kept_evidence_sessions", "full_history_tokens"):
            if hasattr(case.item, key):
                metrics[key] = getattr(case.item, key)
        metrics.setdefault("evidence_cohort", "complete" if case.item.evidence_spans else "absent")
    elif case.suite == "nolima":
        metrics["split_kind"] = case.item.split_kind
    return dict(text=text, **result, **metrics)


class _Run:
    def __init__(self, args, report):
        from hegelkv.sota_bench.run_sota_eval import _load_model

        self.args, self.report = args, report
        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        if str(args.model_path) == "tiny" and device.type == "cpu":
            torch.set_num_threads(1)
        self.tok, model = _load_model(args.model_path, device,
                                      "none" if args.dtype == "fp32" else args.dtype)
        _preflight_qwen(model, device, args.dtype)
        self.engine = SparseQwenEngine(model, self.tok)
        self.limit = rt._limit(self.engine)
        eos = model.generation_config.eos_token_id
        self.stops = [eos] if isinstance(eos, int) else eos or [self.tok.eos_token_id]
        self.encoder_digest = "none"
        self.router = None
        if args.arm == "local_block_layer2_adapt":
            self.router = LocalBlockRepresentativeRouter(self.engine)
        elif args.arm == "semantic_Gsafe" and args.bge_path:
            from hegelkv.v4.w4.run_path_a import _encoder
            self.router = _encoder(args)
            report["semantic_selector"] = "A4_bge"
            report["external_prior"] = ("tiny_test_encoder" if str(args.bge_path) == "tiny"
                                        else str(args.bge_path))
            report["encoder_weight_bytes"] = rt.tensor_bytes(list(self.router.model.parameters()))
        if self.router:
            self.encoder_digest = self.router.encoder_digest
        report.update(max_pos=self.limit, encoder_digest=self.encoder_digest,
                      model_bytes=rt.tensor_bytes(list(model.parameters())))

    def load_cases(self):
        cases = []
        for length in self.args.eval_lens:
            panel, audit = _panel(self.args, self.tok, length)
            self.report["audit"].append(audit)
            cases.extend(panel)
        backend = getattr(self.tok, "backend_tokenizer", None)
        # The offline tiny tokenizer builds its word table while rendering the panel.
        tokenizer_data = (backend.to_str() if backend else repr(self.tok._pieces)
                          if hasattr(self.tok, "_pieces") else _json(self.tok.get_vocab()))
        self.report["tokenizer_digest"] = w4.prompt_hash(tokenizer_data)
        return cases

    def trace(self, case, arm, *, layout=None, ranked=(), counts=None, timings=None,
              metrics=None, status="ok", **extras):
        report = self.report
        route = _route_fields((), (), ())
        if layout is not None:
            indices = layout.physical_token_indices
            reads = _selected_reads(case, indices)
            if ranked and tuple(sorted(ranked)) != reads:
                raise ValueError("the reader did not receive the selected remote pages")
            route = _route_fields(ranked, reads, indices)
            extras.update(q_write=layout.query_start_write_pos, q_read=layout.query_start_read_pos,
                          packed_tokens=len(indices), layout_name=layout.layout_name)
        else:
            route.update(survivor_hash="", route_hash_rope_indep="")
        row = w4.W4TraceRecord(
            run_id=report["run_id"], software_ref=report["software_ref"], seed=self.args.seed,
            tokenizer_digest=report["tokenizer_digest"], encoder_digest=self.encoder_digest,
            gpu_model=report["gpu_model"], gpu_uuid=report["gpu_uuid"], dtype=self.args.dtype,
            max_pos=self.limit, prompt_hash=w4.prompt_hash(case.ids + case.question),
            suite=case.suite, cohort_id=case.cohort_id, pair_id=getattr(case.item, "pair_id", None),
            world=getattr(case.item, "world", None), branch=arm, status=status,
            prefix_hash=case.prefix_hash, question_hash=case.question_hash, state_lineage=None,
            effective_k=len(route["physical_read_ids"]), **route,
            write_layout_hash=layout.write_layout_hash if layout else "",
            read_layout_hash=layout.read_layout_hash if layout else "",
            bytes=counts or _usage(self.engine), timings=timings or w4.W4TimingStats(),
            metrics=metrics or {},
        ).to_dict()
        row.update(arm=arm, length=case.length, prefix_len=len(case.ids),
                   question_len=len(case.question), phase="quality", **extras)
        if status != "ok":
            row["timings"] = None
        return row


def _freeze_routes(run, cases):
    manifest = []
    for case in cases:
        archive = case.archive()
        index = _idf_index(archive.public_ids(), run.engine)
        route = scout.route_idf_lexical(case.question, index, case.eligible, top_k=K)
        ranked = _ranked(route)
        reads = route.chronological_pages()
        if not set(reads) <= set(case.eligible):
            raise ValueError("ineligible frozen IDF route")
        compact = archive.build_layout(reads, name="D", n_online=len(case.question) + 32,
                                       max_pos=run.limit)
        manifest.append(dict(
            cohort_id=case.cohort_id, pair_id=case.item.pair_id, world=case.item.world,
            length=case.length, prefix_hash=case.prefix_hash, question_hash=case.question_hash,
            posting_bytes=index.posting_bytes, **_route_fields(
                ranked, reads, compact.physical_token_indices)))
    # Freeze all items before scoring any arm. Persist a create-only sidecar even
    # if model execution is subsequently interrupted.
    snapshot = _json(manifest)
    run.report["route_manifest_hash"] = w4.prompt_hash(snapshot)
    if run.args.output_json:
        path = run.args.output_json.with_suffix(".routes.json")
        _write_new(path, manifest)
        run.report["route_manifest_path"] = str(path)
    else:
        run.report["route_manifest"] = manifest
    return json.loads(snapshot)


def _geometry_arm(run, case, arm, archive, indices, ref):
    _reset_peak(run.engine)
    reserve = len(case.question) + 32
    ranked = ref["ranked_proposal_ids"]
    reads = _selected_reads(case, indices)
    spec = build_geometry_layout(indices, len(case.ids), arm, n_online=reserve, max_pos=run.limit,
                                 ranked_page_ids=ranked, physical_read_ids=reads)
    run_geometry_arm_pair_check(ref, dict(spec, prefix_hash=w4.prompt_hash(archive.public_ids()),
                                          question_hash=w4.prompt_hash(case.question)))
    layout = archive._pack(indices, arm, spec["write_positions"], spec["read_positions"],
                           spec["q_write"], spec["q_read"], run.limit, reserve)
    if (layout.write_layout_hash, layout.read_layout_hash) != (
            spec["write_layout_hash"], spec["read_layout_hash"]):
        raise ValueError("packed frames differ from the geometry contract")
    # W3 _refill performs the causal write and one rotate_keys_delta per layer.
    start = run.engine._time()
    reader = rt.PackedReader(run.engine, layout, rt._refill(run.engine, layout), source=archive)
    replay_ms = (run.engine._time() - start) * 1000
    result = reader.decode(case.question, max_new_tokens=12, stop_token_ids=run.stops)
    counts = _usage(run.engine, token_id_bytes=archive.token_id_bytes,
                    posting_bytes=ref["posting_bytes"], workspace_bytes=archive.workspace_bytes,
                    packed_kv_bytes=rt.tensor_bytes(reader.kv))
    strat = compute_stratification(reads, case.item.gold_page, case.item.directive_page,
                                  case.item.stale_page, len(case.ids))
    row = run.trace(case, arm, layout=layout, ranked=ranked, counts=counts,
                    timings=w4.W4TimingStats(replay_ms=replay_ms),
                    metrics=_quality(case, run.tok, result, layout), stratification=strat,
                    meta=spec["meta"], paired_hash_verified=True, **strat)
    run_geometry_arm_pair_check(ref, row)
    return row


def _geometry(run, cases):
    routes = _freeze_routes(run, cases)
    for case, ref in zip(cases, routes, strict=True):
        archive = case.archive()
        indices = archive.build_layout(ref["physical_read_ids"], name="D",
                                       n_online=len(case.question) + 32,
                                       max_pos=run.limit).physical_token_indices
        for arm in GEOMETRY_ARMS:
            try:
                row = _geometry_arm(run, case, arm, archive, indices, ref)
            except _REQUEST_FAILURES as exc:
                row = run.trace(case, arm, **_failure(exc))
            run.report["rows"].append(row)


class _TimedDonor(rt.WarmHybridKVStore):
    """Measure selected-page gathers on the W3 transfer stream, including cache lookup."""

    def gather(self, layout, layer_idx, page_ids):
        if not self.stream:
            return super().gather(layout, layer_idx, page_ids)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(self.stream)
        before = self.h2d_bytes
        block = super().gather(layout, layer_idx, page_ids)
        end.record(self.stream)
        if self.h2d_bytes > before:
            self.transfers.append((start, end))
        return block


def _tokenize(tok, text, frozen):
    # W3 constructs some prefixes from separately encoded pieces. BPE merges at
    # their seams must never shift physical pages. Charge the full text encode
    # and explicitly mark any requests that need the original ID segmentation.
    ids = datasets._encode(tok, text)
    if frozen is not None and ids != frozen:
        return frozen, False
    return ids, True


def _content_spans(public, spans, tokenizer, suite):
    """Remove wrapper tokens without changing the physical offsets used by Qwen."""
    from hegelkv.v4.w4.postings import _without_wrappers

    content = []
    for lo, hi in spans:
        start = end = None
        for i, _ in _without_wrappers(public[lo:hi], tokenizer, suite):
            if i != end:
                if start is not None:
                    content.append((lo + start, lo + end))
                start = i
            end = i + 1
        if start is not None:
            content.append((lo + start, lo + end))
    return content


class _Session:
    """One archive lifetime. Only the requested arm can own state here."""

    def __init__(self, run, arm, case, text, reserve):
        self.run, self.arm, self.case = run, arm, case
        self.engine = run.engine
        self.prepared = self.warm = self.legacy = None
        self.posting_bytes = self.dense_bytes = 0
        self.donor_build_ms = 0.
        self.donor_bytes = self.pinned_bytes = 0
        _reset_peak(self.engine)
        start = self.engine._time()
        ids, self.prefix_roundtrip = _tokenize(run.tok, text, case.ids)
        self.archive = rt.RawArchiveStore(ids, visible_spans=case.spans, prefix_version=case.version)
        self._prepare(ids, reserve)
        self.ready = self.engine._time()
        self.ingest_ms = (self.ready - start) * 1000

    def _prepare(self, ids, reserve):
        run, engine, arm, archive = self.run, self.engine, self.arm, self.archive
        n = len(ids)
        if n > 262144:
            raise _Unsupported("archive exceeds the 262K streaming budget")
        if arm == "native_full_kv":
            self.prepared = rt.native_full_kv(engine, archive, n_online=reserve)
        elif arm == "sink_heavy_hitter_eviction":
            tail = n - max(0, n - 512) // 64 * 64
            budget = min(n, 64 + 64 * min(K, len(self.case.eligible)) + tail)
            self.prepared = rt.sink_heavy_hitter_eviction(
                engine, archive, budget=budget, sink_tokens=min(64, n), n_online=reserve)
        elif arm.startswith("legacy_"):
            if n + reserve > run.limit:
                raise rt.UnsupportedPosition("legacy selector requires native coordinates")
            self.legacy = engine.prefill_prefix(ids, self.case.excluded)
            # Includes the legacy full-prefix selector KV and routing tree.
            self.dense_bytes = rt.tensor_bytes(self.legacy)
        elif arm in ("local_block_layer2_adapt", "semantic_Gsafe"):
            if run.router is None:
                raise _Unsupported("semantic_Gsafe requires a local --bge-path")
            public = archive.public_ids()
            if self.case.suite == "r6_retained":
                public = w4.normalize_r6_payloads(public, run.tok)
            if arm == "local_block_layer2_adapt":
                spans = _content_spans(public, self.case.spans, run.tok, self.case.suite)
                archive.summary_index = run.router.build_index(public, visible_spans=spans)
                self.dense_bytes = archive.summary_index.index_bytes
            else:
                archive.summary_index = run.router.build(
                    public, run.tok, visible_spans=self.case.spans, strip_wrappers_suite=self.case.suite)
                self.dense_bytes = archive.summary_index.dense_index_bytes
        else:
            from hegelkv.v4.w4.postings import SparsePostingStore

            # These are W3 IDF controls. Keep the W3 wrapper and original public IDs.
            archive.summary_index = SparsePostingStore.build(ids, visible_spans=self.case.spans)
            self.posting_bytes = archive.summary_index.posting_bytes
            if arm == "b_static_packed":
                start = engine._time()
                self.prepared = rt.native_full_kv(engine, archive, n_online=0)
                self.donor_build_ms = (engine._time() - start) * 1000
                self.donor_bytes = rt.tensor_bytes(self.prepared.kv)
            elif arm in DONOR_ARMS[1:]:
                if len(engine.model.model.layers) <= BOUNDARY:
                    raise _Unsupported("the suffix reader needs layers after boundary 18")
                segment = 4096 if arm == "4k_segment_donor" else (n + 63) // 64 * 64
                if arm == "full_context_donor" and segment > run.limit:
                    raise rt.UnsupportedPosition("full-context donor exceeds native limit")
                start = engine._time()
                self.warm = _TimedDonor(str(run.args.model_path), device=engine.device,
                                         layer_boundary=BOUNDARY)
                self.warm.ingest(engine, archive, segment_size=segment)
                self.donor_build_ms = (engine._time() - start) * 1000
                self.donor_bytes = rt.tensor_bytes(self.warm.host)
                self.pinned_bytes = self.donor_bytes if self.warm.stream else 0

    def _route(self, question, text):
        run, arm, index = self.run, self.arm, self.archive.summary_index
        eligible = self.case.eligible
        if self.legacy is not None:
            return _ranked(_legacy(self.engine, self.legacy, question,
                                   arm.removeprefix("legacy_"), run.args))
        if arm == "local_block_layer2_adapt":
            query = datasets._encode(run.tok, w4.strip_prompt_wrappers(text, self.case.suite))
            return _ranked(run.router.route(query, index, eligible, top_k=K))
        if arm == "semantic_Gsafe":
            ranking, _ = index.score_query(text, eligible_pages=eligible,
                                           strip_wrappers_suite=self.case.suite)
            return tuple(p for p, _ in ranking[:K])
        pages, _ = index.route_idf(question, eligible_pages=eligible, top_k=K)
        return tuple(pages)

    def _reader(self, pages, reserve):
        if self.warm:
            return self.warm.refill(self.engine, pages, n_online=reserve)
        if self.arm == "b_static_packed":
            return rt.b_static_packed(self.engine, self.archive, pages, n_online=reserve,
                                      donor=self.prepared)
        return self.archive.refill(self.engine, pages, n_online=reserve,
                                   name="D" if self.arm == "idf_D" else "Gsafe")

    def query(self, text, frozen=None, *, natural=False):
        if self.archive.prefix_version != self.case.version:
            raise ValueError("attempted to use an invalidated archive")
        if self.warm:
            self.warm.transfers = []
            transferred = self.warm.h2d_bytes
        # Use the same boundary for the end of ingest and first online query.
        # Subsequent shared queries exclude time spent logging prior requests.
        start = self.ready if self.ready is not None else self.engine._time()
        self.ready = None
        question, roundtrip = _tokenize(self.run.tok, text, frozen)
        routed = self.arm not in ("native_full_kv", "sink_heavy_hitter_eviction")
        ranked, route_ms, replay_ms = (), 0., 0.
        reader = self.prepared
        if routed:
            routing = self.engine._time()
            ranked = self._route(question, text)
            if (len(ranked) > K or len(set(ranked)) != len(ranked)
                    or not set(ranked) <= set(self.case.eligible)):
                raise ValueError("duplicate or ineligible page in route")
            replay = self.engine._time()
            route_ms = (replay - routing) * 1000
            reader = self._reader(sorted(ranked), len(question) + 32)
            replay_ms = (self.engine._time() - replay) * 1000
        marks = []
        # PackedReader calls .item() before each callback, so wall timestamps
        # observe completed tokens without a synchronization per decoder layer.
        result = reader.decode(
            question, max_new_tokens=12 if natural and self.case.suite == "r6_retained" else 32,
            stop_token_ids=self.run.stops if natural else (),
            on_token=lambda: marks.append(perf_counter()))
        if not natural and (len(marks) != 32 or len(result["token_ids"]) != 32):
            raise ValueError("fixed-length decode did not deliver 32 tokens")
        h2d_ms, h2d_bytes = 0., 0
        if self.warm:
            self.engine._time()
            h2d_ms = sum(a.elapsed_time(b) for a, b in self.warm.transfers)
            h2d_bytes = self.warm.h2d_bytes - transferred
        times = w4.W4TimingStats(
            ingest_ms=self.ingest_ms, donor_build_ms=self.donor_build_ms,
            route_ms=route_ms, replay_ms=replay_ms, h2d_ms=h2d_ms,
            warm_ttft_ms=(marks[0] - start) * 1000,
            cold_ttft_ms=self.ingest_ms + (marks[0] - start) * 1000,
            decode_8tok_ms=(marks[7] - start) * 1000 if len(marks) >= 8 else 0.,
            decode_32tok_ms=(marks[31] - start) * 1000 if len(marks) >= 32 else 0.,
            itl_ms=(marks[-1] - marks[0]) * 1000 / max(1, len(marks) - 1))
        counts = _usage(self.engine, token_id_bytes=self.archive.token_id_bytes,
                        posting_bytes=self.posting_bytes, dense_index_bytes=self.dense_bytes,
                        packed_kv_bytes=rt.tensor_bytes(reader.kv), h2d_bytes=h2d_bytes,
                        pinned_donor_bytes=self.pinned_bytes, workspace_bytes=self.archive.workspace_bytes)
        extra = dict(prefix_roundtrip=self.prefix_roundtrip, question_roundtrip=roundtrip,
                     donor_bytes=self.donor_bytes)
        if self.archive.summary_index is not None:
            extra["index_ingest_ms"] = self.archive.summary_index.ingest_ms
        if self.arm == "local_block_layer2_adapt":
            extra["local_route_ms"] = self.run.router.route_ms
        if self.warm:
            extra.update(self.warm.stats(), layer_boundary=BOUNDARY, segment_size=self.warm.segment_size)
        if natural:
            metrics = _quality(self.case, self.run.tok, result, reader.layout)
            return self.run.trace(self.case, self.arm, layout=reader.layout, ranked=ranked,
                                  counts=counts, timings=times, metrics=metrics, **extra)
        reads = _selected_reads(self.case, reader.layout.physical_token_indices)
        if routed and tuple(sorted(ranked)) != reads:
            raise ValueError("timed reader did not receive the selected remote pages")
        return dict(cohort_id=self.case.cohort_id, question_hash=w4.prompt_hash(question),
                    prefix_hash=self.case.prefix_hash, bytes=asdict(counts), **extra,
                    write_layout_hash=reader.layout.write_layout_hash,
                    read_layout_hash=reader.layout.read_layout_hash,
                    timings=dict(asdict(times), warm_total_32tok_ms=times.decode_32tok_ms,
                                 cold_total_32tok_ms=self.ingest_ms + times.decode_32tok_ms),
                    **_route_fields(ranked, reads, reader.layout.physical_token_indices))

    def invalidate(self):
        self.archive.invalidate(self.case.version + "/invalidated")
        if self.arm == "semantic_Gsafe" and self.run.router is not None:
            self.run.router._clear()
        self.warm = self.legacy = self.prepared = None


def _request(run, arm, case, *, natural=False):
    prefix, question = run.tok.decode(case.ids), run.tok.decode(case.question)
    session = _Session(run, arm, case, prefix, len(case.question) + 32)
    try:
        return session.query(question, case.question, natural=natural)
    finally:
        session.invalidate()


def _shared_questions(case, prefix):
    """Timing-only lookups derived from the same public archive, without labels."""
    if case.suite == "r6_retained":
        names = list(dict.fromkeys(re.findall(r"(?m)^([A-Za-z]+ [\w-]+)\s*->", prefix)))
        questions = [f"What is the 4-digit code for {name}?" for name in names]
        # Short smoke-test archives have fewer than 32 records.
        if len(questions) < max(Q_VALUES):
            questions.extend(f"What are the codes for {a} and {b}, in that order?"
                             for a in names for b in names if a != b)
        kind = "public_record_lookup"
    else:
        # KU and NoLiMa each provide only one labelled question per archive.
        # Use unscored continuation queries anchored to distinct public passages.
        words = prefix.split()
        anchors = dict.fromkeys(" ".join(words[i:i + 8]) for i in range(0, len(words) - 8, 5))
        questions = [f'What comes immediately after "{snippet}" in the text?' for snippet in anchors]
        kind = "public_passage_continuation"
    n = max(Q_VALUES)
    if len(questions) < n:
        raise _Unsupported("insufficient distinct questions for a shared archive")
    return kind, [f"\n\nQuestion: {questions[i * len(questions) // n]}\nAnswer: " for i in range(n)]


def _shared_archive(run, arm, case):
    prefix = run.tok.decode(case.ids)
    kind, texts = _shared_questions(case, prefix)
    reserve = 32 + max(len(datasets._encode(run.tok, text)) for text in texts)
    session = _Session(run, arm, case, prefix, reserve)
    try:
        samples = [session.query(text) for text in texts]
        if len({s["question_hash"] for s in samples}) != len(texts):
            raise ValueError("shared-archive questions must be distinct after tokenization")
        if any(s["prefix_hash"] != case.prefix_hash for s in samples):
            raise ValueError("shared-archive prefix changed")
        elapsed = [s["timings"]["warm_total_32tok_ms"] for s in samples]
        ttft = [s["timings"]["warm_ttft_ms"] for s in samples]
        transfers = [s["timings"]["h2d_ms"] for s in samples]
        payloads = [s["bytes"]["h2d_bytes"] for s in samples]
        return dict(
            status="ok", cohort_id=case.cohort_id, prefix_hash=case.prefix_hash,
            workload=kind, question_hashes=[s["question_hash"] for s in samples],
            route_hashes=[s["route_hash_rope_indep"] for s in samples],
            ingest_ms=session.ingest_ms, donor_build_ms=session.donor_build_ms,
            donor_bytes=session.donor_bytes, pinned_donor_bytes=session.pinned_bytes,
            per_query_ms=elapsed, per_query_ttft_ms=ttft,
            amortized_ms=amortized_latency_ms(session.ingest_ms, elapsed, Q_VALUES),
            amortized_ttft_ms=amortized_latency_ms(session.ingest_ms, ttft, Q_VALUES),
            amortized_donor_build_ms={str(q): session.donor_build_ms / q for q in Q_VALUES},
            amortized_h2d_ms=amortized_latency_ms(0., transfers, Q_VALUES),
            h2d_bytes={str(q): sum(payloads[:q]) for q in Q_VALUES},
            h2d_ms={str(q): sum(transfers[:q]) for q in Q_VALUES},
            bytes=_max_bytes(samples),
        )
    finally:
        session.invalidate()


def _max_bytes(rows):
    return {key: max((r["bytes"][key] for r in rows), default=0)
            for key in vars(w4.W4ByteAccounting())}


def _failure(exc, **details):
    status = "unsupported" if isinstance(exc, _Unsupported) else rt.failure_status(exc)
    return dict(status=status, error=str(exc), **details)


def _serve_arm(run, arm, cases, locked):
    args = run.args
    samples, failures, rows = [], [], []
    # Warm once per arm, never once per item. Each timed request builds its own
    # archive, then measures the online part of that very same request.
    for i in range(args.warmup):
        case = locked[i % len(locked)]
        try:
            _request(run, arm, case)
        except _REQUEST_FAILURES as exc:
            failures.append(_failure(exc, phase="warmup", cohort_id=case.cohort_id, trial=i))
    for trial in range(args.repetitions):
        for case in locked:
            try:
                sample = _request(run, arm, case)
                samples.append(dict(sample, trial=trial))
            except _REQUEST_FAILURES as exc:
                failures.append(_failure(exc, phase="timing", cohort_id=case.cohort_id, trial=trial))

    # Never score a forced 32-token continuation, even if it happens to end in EOS.
    for case in cases:
        try:
            row = _request(run, arm, case, natural=True)
        except _REQUEST_FAILURES as exc:
            row = run.trace(case, arm, **_failure(exc))
        rows.append(row)
    try:
        # The timing panel may be capped independently of the shared workload.
        shared = _shared_archive(run, arm, cases[0])
    except _REQUEST_FAILURES as exc:
        shared = _failure(exc)
    pooled = {key: pooled_percentiles([s["timings"][key] for s in samples])
              for key in samples[0]["timings"]} if samples else {}
    counts = _max_bytes(rows + samples + ([shared] if "bytes" in shared else []))
    suppressed = len(samples) < 16
    for row in rows:
        row["samples"] = [s for s in samples if s["cohort_id"] == row["cohort_id"]]
        row["p95_suppressed"] = suppressed
    run.report["rows"].extend(rows)
    return dict(arm=arm, n_requests=len(samples), pooled=pooled, failures=failures,
                warmups_completed=args.warmup - sum(f["phase"] == "warmup" for f in failures),
                p95_suppressed=suppressed, bytes=counts, shared_archive=shared,
                amortized_ms=shared.get("amortized_ms"), statuses=dict(Counter(r["status"] for r in rows)))


def _serving(run, cases):
    report = run.report
    locked = _locked_prompts(cases, run.args.timing_prompts)
    report["locked_prompts"] = [dict(cohort_id=c.cohort_id, prefix_hash=c.prefix_hash,
                                     question_hash=c.question_hash) for c in locked]
    report["timing_panel_hash"] = w4.prompt_hash(_json(report["locked_prompts"]))
    report["serving_summary"] = {arm: _serve_arm(run, arm, cases, locked) for arm in run.args.arms}
    summaries = list(report["serving_summary"].values())
    report["bytes"] = _max_bytes(summaries)
    report["p95_suppressed"] = any(s["p95_suppressed"] for s in summaries)
    if len(summaries) == 1:
        for key in ("pooled", "amortized_ms", "shared_archive"):
            report[key] = summaries[0][key]


def execution_plan(args):
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    return dict(config, path="C", run_id=uuid4().hex, software_ref=w4.software_ref(),
                **w4.gpu_identity(args.device), status="dry_run" if args.dry_run else "ok",
                bytes=asdict(w4.W4ByteAccounting(host_ram_bytes=sample_host_ram_bytes())),
                byte_summary="component-wise maxima across requests, process-wide host peak",
                h2d_scope="donor KV and residual payloads, stream time for gathers with misses",
                layer_boundary=BOUNDARY if args.mode == "suffix_donor" else None,
                q_values=Q_VALUES, fixed_tokens=32, quality_pass="natural_eos",
                p95_suppressed=args.timing_prompts * args.repetitions < 16, rows=[], audit=[])


@torch.inference_mode()
def execute(args):
    report = execution_plan(args)
    if args.dry_run:
        return report
    run = _Run(args, report)
    cases = run.load_cases()
    if args.mode == "geometry":
        _geometry(run, cases)
        report["bytes"] = _max_bytes(report["rows"])
    else:
        _serving(run, cases)
    report["statuses"] = dict(Counter(row["status"] for row in report["rows"]))
    if "ok" not in report["statuses"]:
        report["status"] = next(iter(report["statuses"])) if len(report["statuses"]) == 1 else "error"
    w4.assert_finite_json(report)
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.output_json and args.output_json.exists():
        raise FileExistsError(f"refusing to replace {args.output_json}")
    _write_new(args.output_json, execute(args))


if __name__ == "__main__":
    main()
