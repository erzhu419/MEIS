"""Wave 5 T9B. Launch each serving comparator in a fresh process on the same GPU."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import random
import re
from statistics import fmean
import subprocess
from time import perf_counter
from uuid import uuid4

import torch

from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
from ..w3 import runtime as rt
from ..w3.run_t7 import _preflight_qwen
from ..w4.fixture_r6_load import LOAD_CELLS
from ..w4.perf import amortized_latency_ms, pooled_percentiles, sample_host_ram_bytes
from ..w4.state import PublicCausalBindingIndex
from . import contracts as c
from .binding import FastPublicBindingIndex, TokenPieceCache, TypedResolution
from .fixture_r6_w5 import (
    build_minimal_reconstruction_arms, make_abstention_panel, make_shared_multiproject_archive,
    make_w5_load_pair, permute_payloads,
)
from .postings import Wave5PostingStore


PRIMARY = "B3_K1_Gsafe"
COMPACT = "B3_K1_D"
ORIGINAL = "B3_K16_Gsafe"
MASKED = "masked_idf_K16_Gsafe"
SHUFFLED = "shuffled_binding_K1_Gsafe"
NATIVE = "native_full_kv"
ERASED = "erased_state_K1_Gsafe"
SWAPPED = "swapped_state_K1_Gsafe"
SERVING_ARMS = (PRIMARY, COMPACT, ORIGINAL, MASKED, SHUFFLED, NATIVE, ERASED, SWAPPED)
CONTRASTS = (
    ("M1_K1", "M2_K2"),
    ("M2_K2", "M3_K16_neutral"),
    ("M3_K16_neutral", "M4_K16_competing"),
    ("M5_K16_masked_competing", "M4_K16_competing"),
)
Q_VALUES = (1, 8, 32)
PAGE = c.PAGE_SIZE
CODE = re.compile(r"(?<![0-9])[0-9]{4}(?![0-9])")
PERMUTATIONS = 3
QUALITY_TOKENS = 12
TIMED_TOKENS = 32
_serving_owner = None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mode", required=True, choices=("serving", "intervention", "shared_multiproject"))
    p.add_argument("--arm", action="append", choices=SERVING_ARMS)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "cuda:0"))
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--seed", type=int, default=c.CONFIRM_SEED)
    p.add_argument("--eval-len", type=int, choices=(16384, 65536, 262144))
    p.add_argument("--num-records", type=int, choices=(32, 128, 512))
    p.add_argument("--eval-pairs", type=int)
    p.add_argument("--evicted", action="store_true")
    p.add_argument("--timing-prompts", type=int, default=32)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--perm-checks", type=int)
    p.add_argument("--n-archives", type=int, default=8)
    p.add_argument("--output-json", type=Path)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    serving = a.mode == "serving"
    shared = a.mode == "shared_multiproject"
    if serving and len(a.arm or ()) != 1:
        p.error("serving requires exactly one --arm per process")
    if not serving and (a.arm or a.evicted):
        p.error("--arm and --evicted are serving-only")
    a.arm = a.arm[0] if a.arm else None
    if a.arm in (ERASED, SWAPPED) and not a.evicted:
        p.error("erased and swapped state require --evicted")
    if a.seed == 511:
        p.error("seed 511 is reserved for Wave 4")
    a.eval_len = a.eval_len or (65536 if shared else 16384)
    if shared:
        if a.eval_len == 16384 or a.num_records is not None or a.eval_pairs is not None:
            p.error("shared archives require 64K or 262K with fixed vault count and --n-archives")
    else:
        a.num_records = a.num_records or (512 if a.eval_len == 262144 else 32)
        cell = a.eval_len, a.num_records
        if cell not in (LOAD_CELLS if serving else ((16384, 32), (262144, 512))):
            p.error(f"unsupported length and record count for {a.mode}: {cell}")
        if a.eval_pairs is None:
            a.eval_pairs = 64 if a.evicted or not serving or a.eval_len == 262144 else 128
        if a.eval_pairs < 1:
            p.error("--eval-pairs must be positive")
        if a.perm_checks is None:
            a.perm_checks = min(16, a.eval_pairs)
        if not 0 <= a.perm_checks <= a.eval_pairs:
            p.error("--perm-checks must be between 0 and --eval-pairs")
    if a.warmup < 0 or min(a.timing_prompts, a.repetitions, a.n_archives) < 1:
        p.error("invalid timing or archive count")
    if a.device == "auto":
        a.device = "cpu" if str(a.model_path) == "tiny" or not torch.cuda.is_available() else "cuda"
    a.dtype = a.dtype or ("fp32" if a.device == "cpu" else "bf16")
    return a


def _check_gpu(device, uuid):
    """Fail closed on unidentifiable or shared CUDA hardware, outside request timers."""
    if device.type != "cuda":
        return
    if torch.cuda.device_count() != 1 or uuid in ("", "none", "unknown", "None"):
        raise RuntimeError("isolate one GPU with a known UUID using CUDA_VISIBLE_DEVICES")
    target = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    pids = subprocess.check_output(
        ["nvidia-smi", "--id=" + target, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    if set(pids.split()) - {str(os.getpid())}:
        raise RuntimeError(f"GPU {target} is not exclusive to this process")


def _claim_arm(arm):
    """Also enforce isolation when a caller invokes run() directly."""
    global _serving_owner
    pid = os.getpid()
    if _serving_owner and _serving_owner[0] == pid and _serving_owner[1] != arm:
        raise RuntimeError("launch a fresh process for a different serving arm")
    _serving_owner = (pid, arm)


class _Reader:
    def __init__(self, args, report):
        from hegelkv.sota_bench.run_sota_eval import _load_model

        device = torch.device(args.device)
        if device.type == "cpu" and str(args.model_path) == "tiny":
            torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        self.tok, model = _load_model(args.model_path, device,
                                      "none" if args.dtype == "fp32" else args.dtype)
        _preflight_qwen(model, device, args.dtype)
        self.engine = SparseQwenEngine(model, self.tok)
        self.limit = rt._limit(self.engine)
        eos = model.generation_config.eos_token_id
        self.stops = [eos] if isinstance(eos, int) else eos or [self.tok.eos_token_id]
        if str(args.model_path) == "tiny":
            # Tiny allocates word IDs on first use. Reserve the W4 IDF mask in
            # every arm, or only K16 shifts subsequent prompts' vocabulary IDs.
            self.tok.encode(" [CODE]", add_special_tokens=False)
        # Wave 5A populates further singleton pieces lazily during charged ingest.
        self.cache = TokenPieceCache.build(self.tok)
        backend = getattr(self.tok, "backend_tokenizer", None)
        report.update(max_pos=self.limit, model_bytes=rt.tensor_bytes(list(model.parameters())),
                      tokenizer_digest=c.prompt_hash(backend.to_str() if backend else type(self.tok).__name__),
                      token_cache_build_ms=self.cache.build_ms, token_cache_bytes=self.cache.cache_bytes)


@dataclass(slots=True)
class _Session:
    """Only the public archive, approved typed state and optional native KV survive ingest."""
    archive: rt.RawArchiveStore
    eligible: tuple[int, ...]
    version: str
    native: rt.PackedReader | None
    t0: float
    t_tok_end: float
    t_ingest_end: float
    capture_ms: float
    donor_capture_ms: float

    def invalidate(self):
        self.archive.invalidate(self.version + "/invalidated")
        self.native = None
        if (self.archive.prefix_version == self.version or self.archive.authorized_state is not None
                or self.archive.summary_index is not None):
            raise AssertionError("archive invalidation failed")


def _encode_lines(tokenizer, text):
    """Recover shared fixture line boundaries if BPE merged adjacent newlines."""
    ids, encoded = [], {}
    for line in text.splitlines(keepends=True):
        if line not in encoded:
            encoded[line] = tokenizer.encode(line, add_special_tokens=False)
        ids.extend(encoded[line])
    return ids


def _prepare(run, arm, prefix_text, *, version, reserve, seed=0, remove_page=None,
             donor_text=None, shared_length=None):
    """The request boundary takes raw text. Fixture IDs never substitute for an encode."""
    engine, tokenizer = run.engine, run.tok
    if engine.device.type == "cuda":
        torch.cuda.synchronize(engine.device)
        torch.cuda.reset_peak_memory_stats(engine.device)
    t0 = perf_counter()
    ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    if shared_length is not None and len(ids) != shared_length:
        ids = _encode_lines(tokenizer, prefix_text)
    donor_ids = tokenizer.encode(donor_text, add_special_tokens=False) if donor_text is not None else None
    t_tok_end = perf_counter()
    n = len(ids)
    if n % PAGE or (shared_length is not None and n != shared_length):
        raise ValueError("raw tokenization changed the archive page boundaries")
    state = postings = native = None
    capture_ms = donor_ms = 0.
    if arm not in (NATIVE, MASKED) or remove_page is not None:
        state = FastPublicBindingIndex().ingest(ids, tokenizer, token_cache=run.cache)
        capture_ms = state.ingest_ms
        if remove_page is not None:
            state.evict_raw_and_unapproved()
        if arm == SWAPPED:
            donor = FastPublicBindingIndex().ingest(donor_ids, tokenizer, token_cache=run.cache)
            donor_ms = donor.ingest_ms
            donor.evict_raw_and_unapproved()
            state.swap_live_state_from(donor)
        elif arm == ERASED:
            state.erase_live_state()
        elif arm == SHUFFLED:
            state = state.build_shuffled_binding(seed)
        elif arm in (NATIVE, MASKED):
            state = None

    # Visibility is an archive operation *after* capture. RawArchiveStore copies even
    # hidden IDs, so excluding the page from visible_spans alone would retain it.
    spans = ((0, n),)
    if remove_page is not None:
        lo, hi = remove_page * PAGE, (remove_page + 1) * PAGE
        ids[lo:hi] = [0] * PAGE
        spans = ((0, lo), (hi, n))
    eligible = tuple(p for p in range(1, (n - c.LOCAL_WINDOW) // PAGE) if p != remove_page)
    if arm in (ORIGINAL, MASKED):
        postings = Wave5PostingStore.build(ids, tokenizer=tokenizer, visible_spans=spans,
                                            mask_r6_payloads=True, strip_wrappers=True, suite="r6")
    archive = rt.RawArchiveStore(ids, visible_spans=spans, prefix_version=version,
                                 summary_index=postings, authorized_state=state)
    if arm == NATIVE:
        native = rt.native_full_kv(engine, archive, n_online=reserve)
    return _Session(archive, eligible, version, native, t0, t_tok_end, engine._time(),
                    capture_ms, donor_ms)


def _resolve(index, question, eligible):
    link = index.resolve_typed(question, strict_conflict=True)
    if not link.abstained and not set(link.selected_pages).issubset(eligible):
        link = replace(link, status="unauthorized", abstained=True, selected_pages=())
    c.validate_dispatch_decision(c.TypedDispatchDecision(
        "structured_record", link.status, link.selected_pages, link.abstained))
    return link


def _masked_idf(session, tokenizer, query):
    # B1 drops the instruction numeral only after encoding the stripped question.
    four, = tokenizer.encode("4", add_special_tokens=False)
    ids = [t for t in tokenizer.encode(query, add_special_tokens=False) if t != four]
    pages, _ = session.archive.summary_index.route_idf(ids, eligible_pages=session.eligible, top_k=16)
    return tuple(pages)


@dataclass(frozen=True)
class _Route:
    pages: tuple[int, ...]
    link: TypedResolution | None


def _select(run, session, question):
    if session.native is not None:
        return _Route(session.eligible, None)
    query = c.strip_prompt_wrappers(question, "r6")
    state = session.archive.authorized_state
    link = _resolve(state, query, session.eligible) if state is not None else None
    if link and link.abstained:
        return _Route((), link)
    pages = link.selected_pages if link else ()
    if session.archive.summary_index is not None:
        ranked = _masked_idf(session, run.tok, query)
        if link:
            ranked = (*pages, link.resolution.directive_page, *ranked)
        allowed = set(session.eligible)
        pages = tuple(dict.fromkeys(p for p in ranked if p in allowed))[:16]
    return _Route(pages, link)


@dataclass
class _Response:
    route: _Route
    layout: rt.Layout | None
    kv_bytes: int
    result: dict
    start: float
    t_route_end: float
    t_replay_end: float
    marks: list[float]


def _query(run, session, text, *, natural, geometry="Gsafe", frozen=None):
    start = perf_counter()
    archive = session.archive
    c.validate_archive_version(session.version, archive.prefix_version)
    question = run.tok.encode(text, add_special_tokens=False)
    route = frozen if frozen is not None else _select(run, session, text)
    if route.link and route.link.abstained:
        end = perf_counter()
        return _Response(route, None, 0, dict(token_ids=[], stop_reason="abstained"),
                         start, end, end, [])
    reader = session.native
    if reader is None:
        c.validate_no_duplicate_reads(route.pages)
        c.validate_eligible_reads(route.pages, session.eligible)
        layout = archive.build_layout(sorted(route.pages), name=geometry, max_pos=run.limit,
                                      n_online=len(question) + TIMED_TOKENS)
        t_route_end = perf_counter()
        reader = rt.PackedReader(run.engine, layout, rt._refill(run.engine, layout), source=archive)
        t_replay_end = run.engine._time()
    else:
        t_route_end = t_replay_end = perf_counter()
    # PackedReader calls on_token after .item(), once per completed online token.
    marks = []
    result = reader.decode(question, max_new_tokens=QUALITY_TOKENS if natural else TIMED_TOKENS,
                           stop_token_ids=run.stops if natural else (),
                           on_token=lambda: marks.append(perf_counter()))
    if len(marks) != len(result["token_ids"]) or (not natural and len(marks) != TIMED_TOKENS):
        raise ValueError("incomplete online decode")
    return _Response(route, reader.layout, rt.tensor_bytes(reader.kv), result, start,
                     t_route_end, t_replay_end, marks)


def _check_archive(session, expected, removed=None):
    """Detached round-trip and eviction audit. Never supply expected IDs to serving."""
    ids = session.archive.token_ids.tolist()
    if removed is not None:
        lo, hi = removed * PAGE, (removed + 1) * PAGE
        postings = session.archive.summary_index
        if (any(ids[lo:hi]) or removed in session.eligible or
                (postings is not None and removed in postings.posting_pages)):
            raise AssertionError("revoked page persisted in the raw archive or postings")
        expected = expected[:lo] + (0,) * PAGE + expected[hi:]
    if tuple(ids) != expected:
        raise ValueError("raw text and fixture token segmentation differ")
    return c.prompt_hash(ids)


def _read_fields(session, reply):
    layout = reply.layout
    indices = layout.physical_token_indices if layout else ()
    pages = tuple(dict.fromkeys(i // PAGE for i in indices))
    c.validate_chronological_reads(pages)
    c.validate_no_hidden_page_access(pages, session.archive.visible_spans)
    eligible = set(session.eligible)
    reads = tuple(p for p in pages if p in eligible)
    if reads != tuple(sorted(reply.route.pages)) or len(indices) != len(pages) * PAGE:
        raise AssertionError("physical reader pages differ from the frozen selection")
    return dict(page_ids=reply.route.pages, physical_read_ids=reads, effective_k=len(reads),
                route_hash_rope_indep=c.paired_route_hash_rope_independent(reply.route.pages, reads, indices),
                write_layout_hash=layout.write_layout_hash if layout else None,
                read_layout_hash=layout.read_layout_hash if layout else None,
                prefix_len=len(session.archive.token_ids), packed_tokens=len(indices),
                layout_name=layout.layout_name if layout else None)


def _usage(run, session, reply):
    archive = session.archive
    device = run.engine.device
    cuda = device.type == "cuda"
    # _refill uploads packed token IDs and positions as two int64 rows.
    transfer = len(reply.layout.packed_token_ids) * 16 if cuda and reply.layout else 0
    return dict(token_id_bytes=archive.token_id_bytes, workspace_bytes=archive.workspace_bytes,
                state_bytes=archive.authorized_state.state_bytes if archive.authorized_state else 0,
                posting_bytes=archive.summary_index.posting_bytes if archive.summary_index else 0,
                packed_kv_bytes=reply.kv_bytes, host_ram_bytes=sample_host_ram_bytes(),
                peak_device_bytes=torch.cuda.max_memory_allocated(device) if cuda else 0,
                token_cache_bytes=run.cache.cache_bytes, h2d_prefix_input_bytes=transfer)


def _score(tokenizer, reply, answer, stale=None):
    text = tokenizer.decode(reply.result["token_ids"], skip_special_tokens=True)
    match = CODE.search(text)
    code = match[0] if match else ""
    if not code:
        error = "malformed"
    elif code == answer:
        error = "correct"
    elif code == stale:
        error = "designated_stale"
    elif code in CODE.findall(tokenizer.decode(reply.layout.packed_token_ids)):
        error = "other_displayed_code"
    else:
        error = "unseen_code"
    link = reply.route.link
    return dict(prediction=code, exact_4digit=error == "correct", stale_copy=error == "designated_stale",
                error_class=error, stop_reason=reply.result["stop_reason"],
                generated_tokens=len(reply.result["token_ids"]),
                link_status=link.status if link else "not_applicable",
                abstained=link.abstained if link else False)


def _pair(args, tokenizer, index):
    return make_w5_load_pair(tokenizer, args.eval_len, args.num_records, args.seed,
                             index=index, historical=False)


def _open_world(run, args, pair, index, world):
    docs = pair.control_doc, pair.revision_doc
    doc, other = docs[world], docs[1 - world]
    seed = random.Random(f"route/{args.seed}/{index}").getrandbits(63)
    removed = doc.directive_page if args.evicted else None
    session = _prepare(
        run, args.arm, doc.archive + doc.suffix, version=uuid4().hex,
        reserve=len(doc.question_ids) + TIMED_TOKENS, seed=seed, remove_page=removed,
        donor_text=other.archive + other.suffix if args.arm == SWAPPED else None,
    )
    return session, doc, other, removed, seed


def _locked_prompts(n_pairs, count):
    """Path C pair midpoints, alternating worlds before taking the other member."""
    # Small quality overrides should not silently reduce the requested timing panel.
    n_pairs = max(n_pairs, (count + 1) // 2)

    def spaced(n):
        return [(2 * i + 1) * n_pairs // (2 * n) for i in range(n)]

    panel = [(p, i % 2) for i, p in enumerate(spaced(min(n_pairs, count)))]
    panel.extend((p, 1 - p % 2) for p in spaced(count - len(panel)))
    return panel


def _timestamps(reply):
    return dict(t_query=reply.start, t_route_end=reply.t_route_end, t_replay_end=reply.t_replay_end,
                t_first_tok=reply.marks[0], t_8tok=reply.marks[7], t_32tok=reply.marks[31])


def _timings(session, cold, warm):
    t0, tok, ready = session.t0, session.t_tok_end, session.t_ingest_end
    first = cold.marks[0]
    return dict(
        tokenize_ms=(tok - t0) * 1000, ingest_ms=(ready - tok) * 1000,
        capture_ms=session.capture_ms, donor_capture_ms=session.donor_capture_ms,
        tokenize_plus_archive_floor_ms=(ready - t0) * 1000,
        route_ms=(cold.t_route_end - ready) * 1000,
        replay_ms=(cold.t_replay_end - cold.t_route_end) * 1000,
        true_cold_ttft_ms=(first - t0) * 1000,
        true_cold_8tok_ms=(cold.marks[7] - t0) * 1000,
        true_cold_32tok_ms=(cold.marks[31] - t0) * 1000,
        pretokenized_cold_ttft_ms=(first - tok) * 1000,
        pretokenized_ttft_ms=(first - tok) * 1000,
        pretokenized_cold_32tok_ms=(cold.marks[31] - tok) * 1000,
        itl_ms=(cold.marks[31] - first) * 1000 / 31,
        warm_ttft_ms=(warm.marks[0] - warm.start) * 1000,
        warm_8tok_ms=(warm.marks[7] - warm.start) * 1000,
        warm_32tok_ms=(warm.marks[31] - warm.start) * 1000,
        warm_itl_ms=(warm.marks[31] - warm.marks[0]) * 1000 / 31,
    )


def _timed_request(run, args, index, world):
    pair = _pair(args, run.tok, index)
    session, doc, _, removed, _ = _open_world(run, args, pair, index, world)
    try:
        geometry = "D" if args.arm == COMPACT else "Gsafe"
        cold = _query(run, session, doc.question, natural=False, geometry=geometry)
        warm = _query(run, session, doc.question, natural=False, geometry=geometry)
        prefix_hash = _check_archive(session, doc.prefix_ids, removed)
        fields = _read_fields(session, cold)
        if cold.route != warm.route or fields != _read_fields(session, warm):
            raise AssertionError("warm query changed the frozen route")
        sample = dict(pair_id=index, world=world, prefix_hash=prefix_hash,
                      question_hash=c.prompt_hash(doc.question_ids), **fields,
                      **_usage(run, session, cold))
        if not cold.marks:
            return dict(sample, status="abstained", link_status=cold.route.link.status,
                        timings=dict(tokenize_plus_archive_floor_ms=(session.t_ingest_end - session.t0) * 1000))
        return dict(sample, status="ok", timings=_timings(session, cold, warm),
                    timestamps=dict(t0=session.t0, t_tok_end=session.t_tok_end,
                                    t_ingest_end=session.t_ingest_end, **_timestamps(cold)),
                    warm_timestamps=_timestamps(warm))
    finally:
        session.invalidate()


def _timing_panel(run, args, report):
    locked = _locked_prompts(args.eval_pairs, args.timing_prompts)
    samples, failures, panel, floors = [], [], [], []
    for i in range(args.warmup):
        sample = _timed_request(run, args, *locked[i % len(locked)])
        if sample["status"] != "ok":
            failures.append(dict(sample, phase="warmup", trial=i))
    for trial in range(args.repetitions):
        for position, (index, world) in enumerate(locked):
            sample = _timed_request(run, args, index, world)
            floors.append(sample["timings"]["tokenize_plus_archive_floor_ms"])
            identity = {k: sample[k] for k in ("pair_id", "world", "prefix_hash", "question_hash")}
            if trial == 0:
                panel.append(identity)
            elif identity != panel[position]:
                raise AssertionError("timing panel changed across repetitions")
            if sample["status"] == "ok":
                samples.append(dict(sample, trial=trial))
            else:
                failures.append(dict(sample, phase="timing", trial=trial))
    pooled = {key: pooled_percentiles([s["timings"][key] for s in samples])
              for key in samples[0]["timings"]} if samples else {}
    pooled["tokenize_plus_archive_floor_ms"] = pooled_percentiles(floors)
    report.update(locked_prompts=panel, timing_panel_hash=c.prompt_hash(json.dumps(panel)),
                  warmup=args.warmup, repetitions=args.repetitions, timing_prompts=len(locked),
                  samples=samples, n_requests=len(samples), failures=failures,
                  pooled=pooled, p95_suppressed=len(samples) < 16,
                  cold_speed_floor_exceeded=pooled["tokenize_plus_archive_floor_ms"]["p50"] >= 180.0)
    if failures:
        report["status"] = "incomplete"


def _audit_parity(tokenizer, state, doc, other, arm, seed):
    """Offline W4 check after the answer. No reference state enters a request."""
    ref = PublicCausalBindingIndex().ingest(doc.prefix_ids, tokenizer)
    if arm == SHUFFLED:
        ref = ref.build_shuffled_binding(seed)
    elif arm == ERASED:
        ref.erase_live_state()
    elif arm == SWAPPED:
        ref.swap_live_state_from(PublicCausalBindingIndex().ingest(other.prefix_ids, tokenizer))
    if ref.serialize() != state.serialize():
        raise AssertionError("fast public state differs from Wave 4")


def _quality_world(run, args, pair, index, world, *, audit):
    session, doc, other, removed, seed = _open_world(run, args, pair, index, world)
    try:
        reply = _query(run, session, doc.question, natural=True,
                       geometry="D" if args.arm == COMPACT else "Gsafe")
        prefix_hash = _check_archive(session, doc.prefix_ids, removed)
        state = session.archive.authorized_state
        if audit and state is not None:
            _audit_parity(run.tok, state, doc, other, args.arm, seed)
        reads = _read_fields(session, reply)
        link = reply.route.link
        pages = reads["physical_read_ids"]
        row = dict(
            arm=args.arm, pair_id=index, world=world, prefix_hash=prefix_hash,
            question_hash=c.prompt_hash(doc.question_ids),
            linked_payload_hit=(link.selected_pages == (doc.gold_page,) and doc.gold_page in pages
                                if link else None),
            active_and_directive_hit=doc.live_page in pages and doc.directive_page in pages,
            target_hit=doc.gold_page in pages, capture_ms=session.capture_ms,
            donor_capture_ms=session.donor_capture_ms, eviction_verified=removed is not None,
            state_source_world=1 - world if args.arm == SWAPPED else world if state else None,
            **reads, **_usage(run, session, reply), **_score(run.tok, reply, doc.answer, doc.stale),
        )
        # W3 layout.survivor_hash includes payload values. Compare the actual
        # coordinates and complete typed state independently of those values.
        signature = (state.serialize() if state else None, reply.route,
                     reply.layout.physical_token_indices if reply.layout else ())
        return row, signature
    finally:
        session.invalidate()


def _summarize(rows):
    """Pair before averaging. Include abstentions in every accuracy denominator."""
    by_pair = {}
    for row in rows:
        pair = by_pair.setdefault(row["pair_id"], {})
        if row["world"] in pair:
            raise ValueError("duplicate world")
        pair[row["world"]] = row
    joint = {}
    for key, pair in by_pair.items():
        if pair.keys() != {0, 1}:
            raise ValueError("incomplete pair")
        joint[key] = all(r["exact_4digit"] for r in pair.values())
        for r in pair.values():
            r["both_world_exact"] = joint[key]
    metrics = dict(both_world_exact=list(joint.values()), world_exact=[r["exact_4digit"] for r in rows],
                   stale_rate=[r["stale_copy"] for r in rows])
    if rows[0].get("linked_payload_hit") is not None:
        metrics["linked_payload_hit"] = [r["linked_payload_hit"] for r in rows]
    summary = dict(pairs=len(joint), worlds=len(rows), counts={}, exact_binomial_ci={},
                   abstentions=sum(r["abstained"] for r in rows),
                   error_counts=dict(Counter(r["error_class"] for r in rows)))
    for name, values in metrics.items():
        successes, n = sum(values), len(values)
        summary[name] = successes / n
        summary["counts"][name] = dict(successes=successes, n=n)
        summary["exact_binomial_ci"][name] = c.exact_clopper_pearson_interval(successes, n)
    return summary, joint


def _serving(run, args, report):
    if args.arm == NATIVE and args.eval_len + TIMED_TOKENS > run.limit:
        report.update(status="unsupported_pos_limit", n_requests=0, samples=[], pooled={},
                      cold_speed_floor_exceeded=None)
        return
    _timing_panel(run, args, report)
    # A high ingest floor rules out a cold speed claim. Keep the entire quality pass.
    checks = args.perm_checks if args.arm != NATIVE else 0
    for index in range(args.eval_pairs):
        pair = _pair(args, run.tok, index)
        originals = [_quality_world(run, args, pair, index, w, audit=True) for w in range(2)]
        if args.evicted and originals[0][0]["prefix_hash"] != originals[1][0]["prefix_hash"]:
            raise AssertionError("evicted worlds differ outside approved state")
        for row, _ in originals:
            row.update(payload_perm_route_changes=0 if index < checks else None, rebound_exact=[])
            report["rows"].append(row)
        if index < checks:
            for attempt in range(PERMUTATIONS):
                changed = permute_payloads(pair, seed=f"payload/{args.seed}/{index}/{attempt}")
                for world, (row, signature) in enumerate(originals):
                    rebound, actual = _quality_world(run, args, changed, index, world, audit=False)
                    if signature != actual:
                        raise AssertionError(f"payload-dependent route at pair {index} world {world}")
                    row["rebound_exact"].append(rebound["exact_4digit"])
    summary, _ = _summarize(report["rows"])
    checked = [r["payload_perm_route_changes"] for r in report["rows"]
               if r["payload_perm_route_changes"] is not None]
    report.update(summary=summary, perm_checks=checks, payload_permutations=PERMUTATIONS,
                  archive_invalidation_verified=True, perm_checked_worlds=len(checked),
                  payload_perm_route_changes=sum(checked))


def _contrasts(joint):
    results = []
    for better, reference in CONTRASTS:
        lhs, rhs = joint[better], joint[reference]
        if lhs.keys() != rhs.keys():
            raise ValueError("contrasts require identical pair IDs")
        diffs = [int(lhs[i]) - int(rhs[i]) for i in sorted(lhs)]
        b, discordant_c = diffs.count(1), diffs.count(-1)
        ci = c.paired_bootstrap_ci(diffs)
        results.append(dict(better=better, reference=reference, b=b, c=discordant_c,
                            delta_pp=100 * ci["mean"], paired_bootstrap_ci=ci,
                            exact_mcnemar_two_sided=c.exact_mcnemar_two_sided(b, discordant_c)))
    adjusted = c.holm_adjust([r["exact_mcnemar_two_sided"] for r in results])
    for row, p in zip(results, adjusted, strict=True):
        ci = row["paired_bootstrap_ci"]
        row.update(holm_adjusted_p=p, credited=ci["mean"] >= .05 and ci["lo"] > 0 and p < .05)
    return results


def _intervention_world(run, args, doc, index, world):
    session = _prepare(run, ORIGINAL, doc.archive + doc.suffix, version=uuid4().hex,
                       reserve=len(doc.question_ids) + TIMED_TOKENS)
    try:
        _check_archive(session, doc.prefix_ids)
        query = c.strip_prompt_wrappers(doc.question, "r6")
        link = _resolve(session.archive.authorized_state, query, session.eligible)
        if link.abstained:
            raise ValueError("matched reconstruction requires one authorized B3 link")
        rank = _masked_idf(session, run.tok, query)
        # The only access to the record inventory is in this post-selection fixture.
        arms = build_minimal_reconstruction_arms(
            doc, link.selected_pages[0], link.resolution.directive_page, rank,
            session.eligible, run.tok, doc.prefix_ids, seed=args.seed)
        rows = []
        for name, arm in arms.items():
            archive = rt.RawArchiveStore(arm.prefix_ids, prefix_version=session.version)
            edited = replace(session, archive=archive)
            try:
                reply = _query(run, edited, doc.question, natural=True, frozen=_Route(arm.page_ids, link))
                rows.append(dict(pair_id=index, world=world, arm=name,
                                 question_hash=c.prompt_hash(doc.question_ids),
                                 **_read_fields(edited, reply),
                                 **_score(run.tok, reply, doc.answer, doc.stale)))
            finally:
                edited.invalidate()
        expected_k = {"M1_K1": 1, "M2_K2": 2, "M3_K16_neutral": 16,
                      "M4_K16_competing": 16, "M5_K16_masked_competing": 16}
        if {r["arm"]: r["effective_k"] for r in rows} != expected_k:
            raise AssertionError("incomplete reconstruction arms or budgets")
        for key in ("page_ids", "write_layout_hash", "read_layout_hash"):
            if len({r[key] for r in rows if expected_k[r["arm"]] == 16}) != 1:
                raise AssertionError(f"unmatched K16 intervention {key}")
        _audit_parity(run.tok, session.archive.authorized_state, doc, None, ORIGINAL, args.seed)
        return rows
    finally:
        session.invalidate()


def _intervention(run, args, report):
    rows = report["rows"]
    for index in range(args.eval_pairs):
        pair = _pair(args, run.tok, index)
        for world, doc in enumerate((pair.control_doc, pair.revision_doc)):
            rows.extend(_intervention_world(run, args, doc, index, world))
    summary, joint = {}, {}
    for name in dict.fromkeys(r["arm"] for r in rows):
        summary[name], joint[name] = _summarize([r for r in rows if r["arm"] == name])
    report.update(summary=summary, contrasts=_contrasts(joint), primary_metric="both_world_exact",
                  label="primary_diagnostic" if args.eval_len == 16384 else "directional_replication")


def _negative_panel(run, seed):
    counts, abstentions, statuses = Counter(), Counter(), Counter()
    unauthorized = mismatches = 0
    for case in make_abstention_panel(run.tok, seed=seed):
        index = FastPublicBindingIndex().ingest(case.prefix_ids, run.tok, token_cache=run.cache)
        link = index.resolve_typed(case.question_text, strict_conflict=True)
        c.validate_dispatch_decision(c.TypedDispatchDecision(
            "structured_record", link.status, link.selected_pages, link.abstained))
        counts[case.category] += 1
        statuses[link.status] += 1
        abstentions[case.category] += int(link.abstained)
        unauthorized += int(not link.abstained or bool(link.selected_pages))
        mismatches += int(link.status != case.expected_status)
    if sum(counts.values()) != 128:
        raise ValueError("incomplete negative panel")
    return dict(n_queries=sum(counts.values()), counts=dict(counts), abstentions=dict(abstentions),
                statuses=dict(statuses), unauthorized_resolves=unauthorized, status_mismatches=mismatches)


def _shared_archive(run, args, idx, capacity):
    projects = capacity if idx % 2 else 32
    fixture = make_shared_multiproject_archive(
        run.tok, args.eval_len, projects, vault_count=capacity, seed=args.seed, archive_index=idx)
    archive_id = f"{args.seed}/{args.eval_len}/{idx}"
    session = _prepare(run, PRIMARY, fixture.archive_text, version=archive_id, reserve=0,
                       shared_length=args.eval_len)
    try:
        rows = []
        for q in fixture.questions:
            reply = _query(run, session, q.question_text, natural=True)
            elapsed = reply.marks or [reply.t_route_end]
            rows.append(dict(
                archive_id=archive_id, num_projects=projects, question_id=q.question_id,
                question_hash=c.prompt_hash(q.question_ids), intent=q.intent,
                direct_vault_question=f"Project {q.project}" not in q.question_text,
                linked_payload_hit=reply.route.pages == (q.gold_page,),
                query_ms=(elapsed[-1] - reply.start) * 1000,
                ttft_ms=(elapsed[0] - reply.start) * 1000 if reply.marks else None,
                **_read_fields(session, reply), **_score(run.tok, reply, q.answer),
            ))
        if (len({q.project for q in fixture.questions}) != 32
                or len({p for q in fixture.questions for p in (q.initial_page, q.live_page)}) != 64
                or Counter(r["intent"] for r in rows) != {"current": 16, "initial": 16}
                or len({r["question_hash"] for r in rows}) != 32
                or any(r["direct_vault_question"] for r in rows)):
            raise ValueError("shared workload requires 32 distinct project questions")
        prefix_hash = _check_archive(session, fixture.prefix_ids)
        state = session.archive.authorized_state
        _audit_parity(run.tok, state, fixture, None, PRIMARY, args.seed)
        ingest = (session.t_ingest_end - session.t0) * 1000
        ttft = [r["ttft_ms"] for r in rows]
        supported = [q for q in Q_VALUES if None not in ttft[:q]]
        amortized_ttft = amortized_latency_ms(ingest, [t for t in ttft if t is not None], supported)
        return dict(
            archive_id=archive_id, num_projects=projects, vault_count=capacity,
            prefix_hash=prefix_hash, state_bytes=state.state_bytes, capture_ms=session.capture_ms,
            ingest_ms=ingest, n_queries=len(rows), world_exact=fmean(r["exact_4digit"] for r in rows),
            amortized_ms=amortized_latency_ms(ingest, [r["query_ms"] for r in rows], Q_VALUES),
            amortized_ttft_ms={str(q): amortized_ttft.get(str(q)) for q in Q_VALUES},
        ), rows
    finally:
        session.invalidate()


def _shared_summary(archives, rows):
    clusters = {a["archive_id"]: [] for a in archives}
    for r in rows:
        clusters[r["archive_id"]].append(r["exact_4digit"])
    ci = c.cluster_bootstrap_ci(clusters)
    latency = {str(q): c.cluster_bootstrap_ci(
        {a["archive_id"]: [a["amortized_ms"][str(q)]] for a in archives}) for q in Q_VALUES}
    return dict(n_archives=len(archives), n_queries=len(rows), world_exact=ci["mean"],
                linked_payload_hit=fmean(r["linked_payload_hit"] for r in rows),
                direct_vault_questions=sum(r["direct_vault_question"] for r in rows),
                abstentions=sum(r["abstained"] for r in rows), cluster_bootstrap_ci=ci,
                amortized_ms={k: v["mean"] for k, v in latency.items()},
                amortized_ms_cluster_bootstrap_ci=latency)


def _shared(run, args, report):
    capacity = 128 if args.eval_len == 65536 else 512
    archives, rows = [], report["rows"]
    for idx in range(args.n_archives):
        archive, sample = _shared_archive(run, args, idx, capacity)
        archives.append(archive)
        rows.extend(sample)
    by_count = {}
    for n in sorted({a["num_projects"] for a in archives}):
        by_count[str(n)] = _shared_summary([a for a in archives if a["num_projects"] == n],
                                           [r for r in rows if r["num_projects"] == n])
    negative = _negative_panel(run, args.seed)
    report.update(archives=archives, q_values=Q_VALUES, summary=_shared_summary(archives, rows),
                  by_num_projects=by_count, abstention_panel=negative,
                  unauthorized_resolves=negative["unauthorized_resolves"])


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    report = dict(track="T9B", mode=args.mode, arm=args.arm, primary_arm=PRIMARY, eval_len=args.eval_len,
                  num_records=args.num_records, eval_pairs=args.eval_pairs, evicted=args.evicted,
                  seed=args.seed, model_path=str(args.model_path), device=args.device, dtype=args.dtype,
                  run_id=uuid4().hex, pid=os.getpid(), software_ref=c.software_ref(),
                  **c.gpu_identity(device), status="ok", rows=[],
                  quality_pass="natural_eos", max_quality_tokens=QUALITY_TOKENS)
    if args.mode == "serving":
        _claim_arm(args.arm)
        _check_gpu(device, report["gpu_uuid"])
    reader = _Reader(args, report)
    if args.mode == "serving":
        try:
            _serving(reader, args, report)
        except rt.UnsupportedPosition as exc:
            report.update(status=rt.failure_status(exc), error=str(exc))
        _check_gpu(device, report["gpu_uuid"])
    elif args.mode == "intervention":
        _intervention(reader, args, report)
    else:
        _shared(reader, args, report)
    report.update(token_cache_final_bytes=reader.cache.cache_bytes,
                  token_cache_lazy_build_ms=reader.cache.build_ms - report["token_cache_build_ms"])
    c.assert_finite_json(report)
    return report


def main(argv=None):
    args = parse_args(argv)
    path = args.output_json
    if path and path.exists() and not args.overwrite:
        raise FileExistsError(f"refusing to replace {path} without --overwrite")
    report = run(args)
    payload = json.dumps(report, allow_nan=False)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if args.overwrite else "x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
