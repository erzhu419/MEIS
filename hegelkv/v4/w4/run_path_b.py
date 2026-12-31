"""Run paired Wave 4 binding, intervention and record-density experiments."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random
import re
from statistics import fmean
import sys
from time import perf_counter
import uuid

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from hegelkv.sota_bench.datasets import _r6_question
from hegelkv.v4.w3 import scout
from hegelkv.v4.w3.runtime import RawArchiveStore, tensor_bytes
from hegelkv.v4.w4 import contracts as w4
from hegelkv.v4.w4.fixture_r6_load import LOAD_CELLS, make_load_pair, permute_payloads
from hegelkv.v4.w4.postings import SparsePostingStore
from hegelkv.v4.w4.state import BindingResolution, PublicCausalBindingIndex
from remapkv.regime2.stage0a_benchmark import make_neutral_directive_pair, make_pair


SUITES = ("w3_r6_retained", "w3_r6_evicted", "load_retained", "load_evicted", "heldout_wording")
ARMS = ("B0_w3_idf", "B1_masked_idf", "B2_record_random", "B3_public_binding",
        "B4_shuffled_binding", "B5_located_regex", "B6_erased_state", "B7_swapped_state")
B0, B1, B2, B3, B4, B5, B6, B7 = ARMS
PAGE = 64
TAIL = 512
GENERATE = 12
PERMUTATIONS = 3


def _arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=SUITES, default=SUITES[0])
    p.add_argument("--eval-lens", nargs="+", type=int)
    p.add_argument("--num-records", nargs="+", type=int)
    p.add_argument("--eval-pairs", type=int)
    p.add_argument("--k-values", nargs="+", type=int, choices=(1, 16))
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--model-path", type=Path, default=Path("tiny"))
    p.add_argument("--seed", type=int, default=511)
    p.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--route-only", action="store_true")
    p.add_argument("--output-json", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    w3 = args.suite.startswith("w3_")
    args.evicted = args.suite.endswith("_evicted")
    if args.eval_pairs is None:
        args.eval_pairs = 128 if w3 else 64
    if args.eval_pairs <= 0:
        p.error("--eval-pairs must be positive")
    cells = LOAD_CELLS[:2] if w3 else LOAD_CELLS
    args.cells = [(length, n) for length, n in cells
                  if (not args.eval_lens or length in args.eval_lens)
                  and (not args.num_records or n in args.num_records)]
    if (not args.cells or set(args.eval_lens or ()) - {l for l, _ in args.cells}
            or set(args.num_records or ()) - {n for _, n in args.cells}):
        p.error(f"unsupported length or record count for {args.suite}, choose from {cells}")
    args.arms = tuple(dict.fromkeys(args.arms or ((B3, B5, B6, B7) if args.evicted else ARMS[:5])))
    args.k_values = tuple(dict.fromkeys(args.k_values or ((1,) if args.evicted else (1, 16))))
    if B5 in args.arms and args.suite == "heldout_wording":
        p.error("B5 is a located positive control for the original grammar only")
    return args


def _pair(args, tokenizer, length, n, index):
    if not args.suite.startswith("w3_"):
        grammar = "heldout_wording" if args.suite == "heldout_wording" else "standard"
        return make_load_pair(tokenizer, length, n, args.seed, index=index, grammar=grammar)
    # Reproduce datasets.load_r6_items' exact seed and raw prompt, a pair at a time.
    seed = random.Random(f"v3/r6/test/{args.seed}/{length}").getrandbits(63)
    pair = make_pair(tokenizer, length, "test", seed, index=index, page_size=PAGE, local_window=TAIL)
    question = tuple(_r6_question(tokenizer, pair.control_doc.question_ids, "raw"))
    return replace(pair, control_doc=replace(pair.control_doc, question_ids=question),
                   revision_doc=replace(pair.revision_doc, question_ids=question))


@dataclass(frozen=True)
class _Public:
    ids: tuple[int, ...]
    question: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    eligible: tuple[int, ...]


@dataclass(frozen=True)
class _Route:
    pages: tuple[int, ...]
    ingest_ms: float
    route_ms: float
    posting_bytes: int = 0
    state_bytes: int = 0
    resolution: BindingResolution | None = None
    record_pages: frozenset[int] | None = None
    state_hash: str | None = None


def _ms(start):
    return (perf_counter() - start) * 1000


def _w3_index(ids, vocab_size):
    """The W3 binary postings, with no semantic scout or embedding allocation."""
    tokens = torch.as_tensor(ids, dtype=torch.long)
    count = len(ids) // PAGE
    keys = torch.unique(tokens * count + torch.arange(len(ids)) // PAGE)
    return scout.ScoutIndex(torch.empty(count, 0), (keys // count).int(), (keys % count).int(),
                            max(vocab_size, int(tokens.max()) + 1), 4 * count)


def _located_control(ids, page, tokenizer):
    """B5 alone gets the annotation. Return only the typed pair across eviction."""
    from hegelkv.sota_bench.run_t5_matrix import _UPDATE

    start = perf_counter()
    public = w4.normalize_r6_payloads(ids[page * PAGE:(page + 1) * PAGE], tokenizer)
    matches = _UPDATE.findall(tokenizer.decode(public))
    if len(matches) != 1:
        raise ValueError("located control requires one original R6 directive")
    return matches[0], page, _ms(start)


def _located_route(control, view, tokenizer):
    from hegelkv.sota_bench.run_t5_matrix import _ENTITY

    (project, alias), page, capture_ms = control
    start = perf_counter()
    directory = {}
    for p in view.eligible:
        public = w4.normalize_r6_payloads(view.ids[p * PAGE:(p + 1) * PAGE], tokenizer)
        for name in re.findall(r"\bVault (\w+) -> ", tokenizer.decode(public)):
            directory[name] = (p,)
    ingest = capture_ms + _ms(start)
    state_bytes = len(json.dumps([project, alias, page, directory], separators=(",", ":")).encode())
    start = perf_counter()
    key, = _ENTITY.findall(tokenizer.decode(view.question))
    linked = directory.get(alias, ()) if key == project else ()
    result = BindingResolution(alias, linked, page, status="active" if linked else "unlinked",
                               entity=project, role="vault")
    pool = frozenset(p for links in directory.values() for p in links)
    return _Route(linked, ingest, _ms(start), state_bytes=state_bytes, resolution=result,
                  record_pages=pool)


def _public_routes(view, tokenizer, captured, donor, control, arms, ks, seed):
    """Select from a public view and typed captures. No scoring labels here."""
    routes = {}
    if B0 in arms:
        start = perf_counter()
        public = RawArchiveStore(view.ids, visible_spans=view.spans).public_ids()
        # Added chat tokens may be question-only and above the base vocabulary.
        index = _w3_index(public, max(tokenizer.vocab_size, max(view.question) + 1))
        ingest = _ms(start)
        start = perf_counter()
        result = scout.route_idf_lexical(view.question, index, view.eligible, top_k=max(ks))
        rank = result.ranked_page_ids[:max(ks)]
        w3_route = _Route(rank, ingest, _ms(start), index.posting_bytes)
        for k in ks:
            routes[B0, k] = replace(w3_route, pages=rank[:k])

    start = perf_counter()
    query = w4.strip_prompt_wrappers(tokenizer.decode(view.question), "r6")
    query_ms = _ms(start)
    masked = None
    if B1 in arms or (16 in ks and set(arms) - {B0, B2}):
        store = SparsePostingStore.build(view.ids, tokenizer=tokenizer, visible_spans=view.spans,
                                         mask_r6_payloads=True, strip_wrappers=True, suite="r6")
        start = perf_counter()
        # Filter after encoding so the adjacent terms keep their original token boundaries.
        four, = tokenizer.encode("4", add_special_tokens=False)
        query_ids = [t for t in tokenizer.encode(query, add_special_tokens=False) if t != four]
        rank, _ = store.route_idf(query_ids, eligible_pages=view.eligible, top_k=max(ks))
        masked = _Route(tuple(rank), store.ingest_ms, _ms(start), store.posting_bytes)
        if B1 in arms:
            for k in ks:
                routes[B1, k] = replace(masked, pages=masked.pages[:k],
                                        route_ms=masked.route_ms + query_ms)

    allowed = set(view.eligible)
    # Match B2 to the final B3 selection regardless of the requested arm order.
    for arm in sorted(arms, key=lambda a: a == B2):
        if arm in (B0, B1):
            continue
        if arm == B5:
            raw = _located_route(control, view, tokenizer)
        else:
            state, ingest = captured
            start = perf_counter()
            if arm == B4:
                state = state.build_shuffled_binding(seed)
            elif arm in (B6, B7):
                state = deepcopy(state)
                if arm == B6:
                    state.erase_live_state()
                else:
                    state.swap_live_state_from(donor[0])
            pool = frozenset(p for links in state.D.values() for p in links if p in allowed)
            ingest += _ms(start)
            if arm == B2:
                for k in ks:
                    start = perf_counter()
                    n_rec = (len(pool.intersection(routes[B3, k].pages))
                             if B3 in arms else min(k, len(pool)))
                    rng = random.Random(seed)
                    rank = rng.sample(sorted(pool), n_rec)
                    if n_rec < k:
                        rank.extend(rng.sample(sorted(allowed - pool), k - n_rec))
                    routes[arm, k] = _Route(tuple(rank), ingest, _ms(start),
                                            state_bytes=4 * len(pool), record_pages=pool)
                continue
            start = perf_counter()
            link = state.resolve(query)
            elapsed = _ms(start) + query_ms
            wire = state.serialize()
            raw = _Route(link.linked_pages, ingest, elapsed, state_bytes=len(wire),
                         resolution=link, record_pages=pool, state_hash=w4.hash_bytes(wire))
        for k in ks:
            # Score the unmodified link separately even on abstention / fallback.
            start = perf_counter()
            candidates = raw.pages[:1]
            fill_ms = fill_ingest = posting_bytes = 0
            if k == 16:
                candidates += (raw.resolution.directive_page,) + masked.pages
                fill_ms = masked.route_ms + (query_ms if arm == B5 else 0)
                fill_ingest, posting_bytes = masked.ingest_ms, masked.posting_bytes
            ranked = tuple(dict.fromkeys(p for p in candidates if p in allowed))[:k]
            routes[arm, k] = replace(
                raw, pages=ranked, ingest_ms=raw.ingest_ms + fill_ingest,
                route_ms=raw.route_ms + _ms(start) + fill_ms, posting_bytes=posting_bytes,
            )
    return routes


def _trial(pair, tokenizer, args, seed):
    """Harness boundary. Capture causally, then construct the matched public views."""
    docs = (pair.control_doc, pair.revision_doc)
    if docs[0].question_ids != docs[1].question_ids:
        raise ValueError("unmatched questions")
    controls = [None, None]
    captures = [None, None]
    for world, doc in enumerate(docs):
        if set(args.arms) - {B0, B1, B5}:
            start = perf_counter()
            state = PublicCausalBindingIndex().ingest(doc.prefix_ids, tokenizer)
            if args.evicted:
                state.evict_raw_and_unapproved()
            captures[world] = state, _ms(start)
        if B5 in args.arms:
            controls[world] = _located_control(doc.prefix_ids, doc.directive_page, tokenizer)

    length = len(docs[0].prefix_ids)
    eligible = tuple(range(1, (length - TAIL) // PAGE))
    spans = ((0, length),)
    if args.evicted:
        neutral = make_neutral_directive_pair(pair, tokenizer)
        docs = neutral.control_doc, neutral.revision_doc
        if docs[0].prefix_ids != docs[1].prefix_ids:
            raise ValueError("evicted worlds must have identical visible prefixes")
        page = docs[0].directive_page
        spans = ((0, page * PAGE), ((page + 1) * PAGE, length))
        eligible = tuple(p for p in eligible if p != page)
    views = [_Public(d.prefix_ids, d.question_ids, spans, eligible) for d in docs]
    routes = [_public_routes(v, tokenizer, captures[i], captures[1 - i], controls[i],
                             args.arms, args.k_values, seed) for i, v in enumerate(views)]
    return views, routes


def _check_permutations(pair, tokenizer, args, seed, original):
    changes = defaultdict(int)
    for attempt in range(PERMUTATIONS):
        altered = permute_payloads(pair, seed=f"payload/{seed}/{attempt}")
        _, rerun = _trial(altered, tokenizer, args, seed)
        for world, routes in enumerate(rerun):
            for key, route in routes.items():
                ref = original[world][key]
                if (ref.pages, ref.resolution, ref.state_hash) != (
                        route.pages, route.resolution, route.state_hash):
                    changes[world, key] += 1
                    if key[0] != B0:
                        raise AssertionError(f"payload-dependent public routing: {key}, world {world}")
    return changes


def _load(args):
    from hegelkv.sota_bench.run_sota_eval import _TinyTokenizer, _load_model
    from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and str(args.model_path) != "tiny" else "cpu"
    if str(args.model_path) == "tiny" and device == "cpu":
        torch.set_num_threads(1)
    if args.route_only:
        if str(args.model_path) == "tiny":
            return _TinyTokenizer(), None
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(args.model_path, local_files_only=True), None
    torch.manual_seed(args.seed)
    tokenizer, model = _load_model(args.model_path, torch.device(device),
                                   "none" if args.dtype == "fp32" else args.dtype)
    return tokenizer, SparseQwenEngine(model, tokenizer)


def _read(engine, archive, view, pages, limit):
    online = len(view.question) + GENERATE
    if engine is None:
        layout = archive.build_layout(pages, name="Gsafe", n_online=online, max_pos=limit)
        return layout, None, 0, 0.
    start = engine._time()
    reader = archive.refill(engine, pages, name="Gsafe", n_online=online)
    replay_ms = (engine._time() - start) * 1000
    eos = engine.model.generation_config.eos_token_id
    stop = eos if isinstance(eos, list) else [eos]
    generated = reader.decode(view.question, max_new_tokens=GENERATE, stop_token_ids=stop)
    text = engine.tokenizer.decode(generated["token_ids"], skip_special_tokens=True)
    # Same first standalone four-digit answer criterion as W3 score_r6_item.
    match = re.search(r"(?<![0-9])[0-9]{4}(?![0-9])", text)
    return reader.layout, match[0] if match else "", tensor_bytes(reader.kv), replay_ms


def _score(doc, initial_page, route, answer, changes):
    """All answer and location comparisons happen after the physical reads."""
    link = route.resolution
    historical = getattr(doc, "historical", False)
    source = doc.init_page if historical else doc.directive_page
    live_page = getattr(doc, "live_page", doc.gold_page)
    hit = doc.gold_page in route.pages
    return dict(
        directive_detected=link.directive_page == source if link else None,
        heading_detected=doc.gold_page in route.record_pages if route.record_pages is not None else None,
        active_and_directive_hit=live_page in route.pages and doc.directive_page in route.pages,
        live_hit=live_page in route.pages, initial_hit=initial_page in route.pages,
        target_hit=hit, stale_included=doc.stale_page in route.pages,
        linked_payload_hit=(link.linked_pages[:1] == (doc.gold_page,) and hit) if link else None,
        exact_4digit=answer == doc.answer if answer is not None else None,
        stale_copy_rate=answer == doc.stale if answer is not None else None,
        payload_perm_route_changes=changes, state_bytes=route.state_bytes,
        ingest_ms=route.ingest_ms, route_ms=route.route_ms,
    )


def _evaluate(pair, index, n, args, tokenizer, engine, metadata):
    seed = random.Random(f"route/{args.seed}/{index}").getrandbits(63)
    views, original = _trial(pair, tokenizer, args, seed)
    changes = _check_permutations(pair, tokenizer, args, seed, original)
    worlds = pair.control_doc, pair.revision_doc
    initial_page = getattr(worlds[0], "initial_page", worlds[0].gold_page)
    historical = getattr(worlds[0], "historical", False)
    grouped = defaultdict(list)
    for world, (doc, view, routes) in enumerate(zip(worlds, views, original)):
        length = len(view.ids)
        archive = RawArchiveStore(view.ids, visible_spans=view.spans, page_size=PAGE)
        hashes = dict(prefix_hash=w4.prompt_hash(view.ids), question_hash=w4.prompt_hash(view.question),
                      prompt_hash=w4.prompt_hash(view.ids + view.question))
        for (arm, k), route in routes.items():
            if historical and arm in (B6, B7):
                continue
            layout, answer, kv_bytes, replay = _read(engine, archive, view, route.pages,
                                                     metadata["max_pos"])
            metrics = _score(doc, initial_page, route, answer, changes[world, (arm, k)])
            if arm == B2:
                metrics["matched_record_count"] = len(route.record_pages.intersection(route.pages))
            indices = layout.physical_token_indices
            reads = tuple(sorted({i // PAGE for i in indices if PAGE <= i < length - TAIL}))
            if reads != tuple(sorted(route.pages)):
                raise ValueError("ranked pages differ from physical reads")
            lineage = {B3: "captured", B4: "shuffled", B5: "located_positive_control",
                       B6: "erased", B7: "swapped"}.get(arm, "stateless")
            trace = w4.W4TraceRecord(
                **metadata, **hashes, cohort_id=f"{args.suite}/{length}/{n}", pair_id=index,
                world=world, branch=arm, status="ok",
                effective_k=len(reads), ranked_proposal_ids=route.pages, physical_read_ids=reads,
                survivor_hash=w4.survivor_hash(indices), write_layout_hash=layout.write_layout_hash,
                read_layout_hash=layout.read_layout_hash,
                route_hash_rope_indep=w4.paired_route_hash_rope_independent(route.pages, reads, indices),
                state_lineage=dict(kind=lineage, source_world=1 - world if arm == B7 else world,
                                   state_hash=route.state_hash),
                bytes=w4.W4ByteAccounting(
                    token_id_bytes=archive.token_id_bytes, posting_bytes=route.posting_bytes,
                    authorized_state_bytes=route.state_bytes, packed_kv_bytes=kv_bytes,
                    workspace_bytes=archive.workspace_bytes,
                ),
                timings=w4.W4TimingStats(ingest_ms=route.ingest_ms, route_ms=route.route_ms,
                                         replay_ms=replay),
                metrics=metrics,
            ).to_dict()
            trace.update(arm=arm, k=k, length=length, num_records=n, historical=historical,
                         query_kind="initial" if historical else "live", route_only=args.route_only,
                         positive_control=arm == B5, layout_name="Gsafe",
                         resolution=asdict(route.resolution) if route.resolution else None)
            grouped[arm, k].append(trace)
    for rows in grouped.values():
        if len(rows) != 2:
            raise ValueError("missing world in paired scores")
        exact = None if args.route_only else all(r["metrics"]["exact_4digit"] for r in rows)
        joint = all(r["metrics"]["target_hit"] for r in rows)
        for row in rows:
            row["metrics"].update(both_world_exact=exact, both_world_page_hit=joint)
            yield row


def _summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (r["length"], r["num_records"], r["arm"], r["k"], r["historical"])
        groups[key].append(r["metrics"])
    for (length, n, arm, k, historical), sample in groups.items():
        result = dict(length=length, num_records=n, arm=arm, k=k, historical=historical,
                      positive_control=arm == B5, pairs=len(sample) // 2, worlds=len(sample))
        for name in sample[0]:
            values = [m[name] for m in sample if m[name] is not None]
            if name == "payload_perm_route_changes":
                result[name] = sum(values)
            else:
                result[name] = fmean(values) if values else None
        yield result


def run(args):
    report = dict(path="B", suite=args.suite, seed=args.seed, eval_pairs=args.eval_pairs, cells=args.cells,
                  grammar="heldout_wording" if args.suite == "heldout_wording" else "standard",
                  arms=args.arms, k_values=args.k_values, dry_run=args.dry_run,
                  model_path=str(args.model_path), dtype=args.dtype, route_only=args.route_only,
                  payload_permutations=PERMUTATIONS, rows=[], summary=[])
    if args.dry_run:
        return report
    tokenizer, engine = _load(args)
    if str(args.model_path) == "tiny":
        digest = w4.prompt_hash(type(tokenizer).__module__ + "." + type(tokenizer).__name__)
    else:
        digest = w4.file_or_dir_digest(args.model_path / "tokenizer.json")
    metadata = dict(
        run_id=uuid.uuid4().hex, software_ref=w4.software_ref(), tokenizer_digest=digest,
        encoder_digest="none", seed=args.seed, suite=args.suite, dtype=args.dtype,
        max_pos=min(32768, engine.model.config.max_position_embeddings) if engine else 32768,
        **w4.gpu_identity(engine.device if engine else "cpu"),
    )
    report.update(metadata)
    for length, n in args.cells:
        for index in range(args.eval_pairs):
            pair = _pair(args, tokenizer, length, n, index)
            report["rows"].extend(_evaluate(pair, index, n, args, tokenizer, engine, metadata))
    report["summary"] = list(_summarize(report["rows"]))
    report["payload_perm_route_changes"] = sum(s["payload_perm_route_changes"]
                                               for s in report["summary"] if s["arm"] != B0)
    w4.assert_finite_json(report)
    return report


def main(argv=None):
    args = _arguments(argv)
    result = run(args)
    w4.assert_finite_json(result)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, allow_nan=False)
            stream.write("\n")
        result = {k: v for k, v in result.items() if k != "rows"}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
