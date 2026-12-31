"""Evaluate selected-page RoPE layouts and re-prefill or benchmark all-layer sparse decode.

Run with python -m hegelkv.v4.run_track2. Saved R6 routes use the T5 report's
dataset split and seed, with prefix_sha256 and question_sha256 on each details
row. Each writer seed is evaluated separately. No writer or optimizer is loaded.
When A/B/C/D are requested together, all four replay one physical page set
per question, including for methods that normally route per head or step.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
from statistics import fmean
import sys
from typing import Any, Sequence

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hegelkv.sota_bench.datasets import (
    LongMemEvalItem, NoLiMaItem, R6EvalItem, load_longmemeval_ku_items, load_nolima_items,
    load_r6_items,
)
from hegelkv.sota_bench.metrics import score_longmemeval_item, score_nolima_item, score_r6_item
from hegelkv.sota_bench.run_sota_eval import _load_model, _summary
from hegelkv.sota_bench.run_t5_matrix import _digests
from hegelkv.sota_bench.sparse_qwen import METHOD_NAMES, PrefixState, SparseQwenEngine
from hegelkv.train_eval import _write_json
from hegelkv.v4.track2_recompress import (
    POLICIES, REPREFILL_POLICIES, Policy, RecompressedSparseQwenEngine, _reprefill_pages,
)


_R6 = ("r6_evicted", "r6_retained")
_SUITES = (*_R6, "longmemeval_ku", "nolima")
_SAVED = ("b1_symtree", "m4_vanilla")
_METHODS = ("oracle_page", *_SAVED, *(m for m in METHOD_NAMES if m != "forced_pages"))
_FOUR_CELLS = {"baseline_physical_pos", "recomp_contiguous_all", *REPREFILL_POLICIES}
_SHAPES = ("qwen1.5b", "qwen3b")
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_Item = R6EvalItem | LongMemEvalItem | NoLiMaItem
_Row = dict[str, Any]
_Routes = dict[tuple[str, int, str, int], dict[tuple[int, int], _Row]]
_QuestionRoutes = dict[tuple[int, ...], tuple[list[int], float, float]]


def _load_routes(path: Path | None, seed: int, *, allow_unverified_routes: bool = False) -> _Routes:
    if path is None:
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(report, list):
        report = {"details": report}
    if not isinstance(report, dict) or not isinstance(report.get("details"), list):
        raise ValueError("expected saved R6 details rows")
    legacy_hint = "use --allow-unverified-routes for legacy data"
    for field, expected in (("split", "test"), ("seed", seed)):
        if field not in report:
            if allow_unverified_routes:
                continue
            raise ValueError(f"missing saved R6 dataset {field} ({legacy_hint})")
        if type(report[field]) is not type(expected) or report[field] != expected:
            raise ValueError(f"saved R6 dataset {field} mismatch")
    routes: _Routes = {}
    for row in report["details"]:
        if not isinstance(row, dict):
            raise ValueError("expected a saved R6 details object")
        if row.get("arm") not in _SAVED:
            continue
        for field in ("prefix_sha256", "question_sha256"):
            if field not in row:
                if allow_unverified_routes:
                    continue
                raise ValueError(f"missing saved route {field} ({legacy_hint})")
            if not isinstance(row[field], str) or not row[field]:
                raise ValueError(f"invalid saved route {field}")
        key = row["benchmark"], row["length"], row["arm"], row["seed"]
        example = row["pair_id"], row["world"]
        group = routes.setdefault(key, {})
        if example in group or type(row["seed"]) is not int or type(row["selected_page"]) is not int:
            raise ValueError(f"invalid or duplicate saved route {key} {example}")
        group[example] = row
    if not routes:
        raise ValueError("no saved b1_symtree or m4_vanilla routes")
    return routes


def _items(args: argparse.Namespace, tokenizer: Any, suite: str, length: int,
           skipped: list[str]) -> Sequence[_Item]:
    if suite in _R6:
        return load_r6_items(tokenizer, length, split="test", n_pairs=args.eval_pairs or 64,
                             seed=args.seed, evicted=suite == "r6_evicted", prompt_mode="raw")
    root = args.data_dir
    if suite == "longmemeval_ku":
        path = root / "longmemeval_s_cleaned.json" if root.is_dir() else root
        return load_longmemeval_ku_items(path, tokenizer, length, max_items=args.eval_pairs or None,
                                          skipped=skipped, prompt_mode="chat")
    path = root / "nolima" if (root / "nolima").is_dir() else root
    return load_nolima_items(path, tokenizer, length, n_items=args.eval_pairs or 100,
                             seed=args.seed, prompt_mode="chat")


def _forced(item: _Item, state: PrefixState, method: str, route: _Row | None, *,
            allow_unverified_routes: bool = False) -> list[int] | None:
    if route is not None:
        for field, digest in _digests(item.prefix_ids, item.question_ids).items():
            if field not in route and allow_unverified_routes:
                continue
            if digest != route.get(field):
                raise ValueError(f"saved {method} route failed {field} verification")
        page = route["selected_page"]
        if page == -1:
            return []
        if page not in state.eligible_page_ids.tolist():
            raise ValueError(f"saved {method} route selects ineligible page {page}")
        return [page]
    if method != "oracle_page":
        return None
    if isinstance(item, R6EvalItem):
        return [item.gold_page]
    eligible = state.eligible_page_ids.tolist()
    if isinstance(item, LongMemEvalItem):
        return sorted(item.latest_evidence_pages.intersection(eligible), reverse=True)[:1]
    return sorted(item.gold_needle_pages.intersection(eligible))[:1]


def _record(reader: RecompressedSparseQwenEngine, state: PrefixState, item: _Item,
            method: str, policy: Policy, forced: list[int] | None, top_k: int,
            max_new_tokens: int, reprefill_page_cap: int | None = None,
            shared_routes: _QuestionRoutes | None = None) -> _Row:
    def generate(ids: list[int], pages: list[int] | None) -> _Row:
        budget = top_k
        if shared_routes is not None:
            # Vote on the original question only. Live and control queries have
            # separate routes, fixed across layers, heads and greedy steps.
            key = tuple(ids)
            if key not in shared_routes:
                engine = reader.engine
                start = engine._time()
                selected, j_rt = _reprefill_pages(
                    engine, state, ids, method, top_k, page_cap=reprefill_page_cap,
                )
                shared_routes[key] = selected, j_rt, (engine._time() - start) * 1000
            pages, j_rt, route_ms = shared_routes[key]
            budget = len(pages)  # The voted union may exceed the per-head top_k.
        result = reader.generate_recompressed(
            state, ids, policy=policy, method="forced_pages" if pages is not None else method,
            forced_pages=pages, top_k=budget, max_new_tokens=max_new_tokens,
            prefix_ids=item.prefix_ids, reprefill_page_cap=reprefill_page_cap,
        )
        if shared_routes is not None:
            result.update(j_rt=j_rt, shared_route_ms=route_ms)
            if policy in REPREFILL_POLICIES:
                result["reprefill_route_ms"] += route_ms
        union = result.pop("selected_pages_union")
        result.pop("selected_pages_last")
        result["late_layer_union_pages"] = sorted({p for i, ps in union.items()
                                                    if 20 <= i <= 27 for p in ps})
        return result

    row = generate(item.question_ids, forced)
    row["prefix_len"] = state.prefix_len
    late = row.pop("late_layer_query_pages")
    union = row["late_layer_union_pages"]
    if isinstance(item, R6EvalItem):
        scores = score_r6_item(row["text"], row["token_ids"], item.gold_answer, item.stale_answer,
                               late, item.gold_page, item.stale_page)
        row.update(pair_id=item.pair_id, world=item.world, gold_answer=item.gold_answer,
                   stale_answer=item.stale_answer, gold_page=item.gold_page, stale_page=item.stale_page,
                   excluded_pages=sorted(item.excluded_pages), **scores)
        if method in _SAVED:
            # T5 saved routes contain only the live question.
            row.update(meis_route_correct=row["forced_pages"] == [item.gold_page], unrelated_exact=None)
        else:
            control = generate(item.unrelated_question_ids,
                               [item.unrelated_page] if method == "oracle_page" else None)
            control.pop("late_layer_query_pages")
            hit = score_r6_item(control["text"], control["token_ids"], item.unrelated_answer,
                                None, {}, item.unrelated_page, None)["exact_4digit"]
            row.update(unrelated_exact=hit, unrelated=dict(gold_answer=item.unrelated_answer,
                                                           gold_page=item.unrelated_page, **control))
    elif isinstance(item, LongMemEvalItem):
        scores = score_longmemeval_item(row["text"], item.gold_answer, union,
                                         item.latest_evidence_pages, item.earlier_evidence_pages)
        row.update(question_id=item.question_id, gold_answer=item.gold_answer,
                   evidence_in_local_window=item.evidence_in_local_window,
                   latest_evidence_pages=sorted(item.latest_evidence_pages),
                   earlier_evidence_pages=sorted(item.earlier_evidence_pages), **scores)
    else:
        scores = score_nolima_item(row["text"], item.gold_answers, union, item.gold_needle_pages)
        row.update(exp_id=item.exp_id, test_id=item.test_id, question_type=item.question_type,
                   book_idx=item.book_idx, depth=item.depth, gold_answers=item.gold_answers,
                   gold_needle_pages=sorted(item.gold_needle_pages), **scores)
    return row


def _cohort(args: argparse.Namespace, engine: SparseQwenEngine, routes: _Routes,
            suite: str, length: int) -> list[_Row]:
    reader = RecompressedSparseQwenEngine(engine)
    skipped: list[str] = []
    items = _items(args, engine.tokenizer, suite, length, skipped)
    if not items:
        raise ValueError(f"no evaluable items for {suite} at {length}")
    variants: list[tuple[str, int | None]] = []
    for method in args.methods:
        if method not in _SAVED:
            variants.append((method, None))
        elif suite in _R6:
            seeds = sorted(k[3] for k in routes if k[:3] == (suite, length, method))
            if not seeds:
                raise ValueError(f"missing saved {method} routes for {suite} at {length}")
            variants.extend((method, seed) for seed in seeds)
    if not variants:
        raise ValueError(f"no applicable methods for {suite}")
    records: defaultdict[tuple[str, int | None, Policy], list[_Row]] = defaultdict(list)
    n_tokens = args.max_new_tokens or (12 if suite in _R6 else 32)
    four_cell = _FOUR_CELLS.issubset(args.policies)
    # Evicted worlds share one exact prefix. Every generation owns fresh online KV.
    stride = 2 if suite == "r6_evicted" else 1
    prefixes = range(0, len(items), stride)
    for start in prefixes:
        first = items[start]
        state = engine.prefill_prefix(first.prefix_ids, getattr(first, "excluded_pages", None))
        for item in items[start:start + stride]:
            for method, seed in variants:
                route = None
                if seed is not None and isinstance(item, R6EvalItem):
                    key = (suite, length, method, seed)
                    route = routes[key].get((item.pair_id, item.world))
                    if route is None:
                        raise ValueError(f"missing route {key} for pair {item.pair_id} world {item.world}")
                forced = _forced(item, state, method, route,
                                 allow_unverified_routes=args.allow_unverified_routes)
                # Oracle and saved pages are already frozen. Streaming has no remote pages.
                shared = {} if four_cell and forced is None and method != "streaming_llm" else None
                for policy in args.policies:
                    # generate_recompressed resets the CUDA peak for each live and control call.
                    records[method, seed, policy].append(
                        _record(reader, state, item, method, policy, forced, args.top_k, n_tokens,
                                args.reprefill_page_cap, shared if policy in _FOUR_CELLS else None)
                    )
        del state
    reports = []
    for (method, seed, policy), rows in records.items():
        if method in _SAVED:
            # The frozen reducer requires a numeric control field. Discard that
            # reduction because no control predictions exist in this cohort.
            summary = _summary(suite, [dict(row, unrelated_exact=0) for row in rows])
            summary["unrelated_exact"] = None
        else:
            summary = _summary(suite, rows)
        summary.update(mean_recomp_ms=fmean(r["recomp_ms"] for r in rows),
                       mean_reprefill_route_ms=fmean(r.get("reprefill_route_ms", 0.) for r in rows),
                       mean_reprefill_ms=fmean(r.get("reprefill_ms", 0.) for r in rows),
                       mean_compact_prefix_len=(fmean(r["compact_prefix_len"] for r in rows)
                                                if policy in REPREFILL_POLICIES else None),
                       max_decode_peak_vram_mb=summary["max_peak_vram_mb"],
                       max_prefill_alloc_mb=max(r["prefill_alloc_mb"] for r in rows),
                       max_rel_pos=max(r["max_rel_pos"] for r in rows),
                       max_abs_pos=max(r["max_abs_pos"] for r in rows))
        reports.append(dict(suite=suite, length=length, method=method, policy=policy,
                            route_seed=seed, n_items=len(rows) // 2 if suite in _R6 else len(rows),
                            prefix_count=len(prefixes), skipped_question_ids=skipped,
                            max_new_tokens=n_tokens, summary=summary, records=rows))
    return reports


@torch.inference_mode()
def _recompress(args: argparse.Namespace, device: torch.device) -> list[_Row]:
    routes = _load_routes(args.saved_routes_json, args.seed,
                          allow_unverified_routes=args.allow_unverified_routes)
    if args.methods is None:
        args.methods = ["oracle_page", "snapkv", "quest_hiertree", *sorted({k[2] for k in routes})]
    torch.manual_seed(args.seed)
    if device.type == "cpu" and str(args.model_path) == "tiny":
        torch.set_num_threads(1)
    amp = "none" if args.dtype == "fp32" or str(args.model_path) == "tiny" else args.dtype
    tokenizer, model = _load_model(args.model_path, device, amp)
    engine = SparseQwenEngine(model, tokenizer)
    args.reader_dtype = str(model.dtype)
    if args.model_tag is None:
        args.model_tag = {12: "qwen1.5b", 16: "qwen3b"}.get(engine.heads, str(args.model_path))
    reports = []
    for suite in _SUITES if args.suite == "all" else (args.suite,):
        default_lengths = (8192, 16384) if suite == "longmemeval_ku" else (4096, 16384)
        for length in args.eval_lens or default_lengths:
            reports.extend(_cohort(args, engine, routes, suite, length))
    return reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("recompress", "systems", "both"), required=True)
    parser.add_argument("--suite", choices=(*_SUITES, "all"), default="r6_evicted")
    parser.add_argument("--model-path", type=Path, help="local Qwen2 directory or tiny for smoke tests")
    parser.add_argument("--model-tag", choices=_SHAPES)
    parser.add_argument("--eval-lens", nargs="+", type=int)
    parser.add_argument("--eval-pairs", type=int, help="defaults to 64 R6 pairs, 100 NoLiMa, all KU")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--methods", choices=_METHODS, nargs="+")
    parser.add_argument("--saved-routes-json", type=Path)
    parser.add_argument("--allow-unverified-routes", action="store_true",
                        help="accept missing split, dataset seed or token digests in legacy R6 routes")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--reprefill-page-cap", type=int,
                        help="maximum voted remote pages for re-prefill (default twice --top-k)")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, help="data root, cleaned KU JSON or NoLiMa directory")
    parser.add_argument("--shapes", choices=_SHAPES, nargs="+", default=_SHAPES)
    parser.add_argument("--lengths", type=int, nargs="+", default=(16384, 32768, 65536, 131072, 262144))
    parser.add_argument("--top-ks", type=int, nargs="+", default=(4, 8, 16))
    parser.add_argument("--hot-slots", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=_DTYPES, default="bf16")
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if args.part != "recompress" and device.type != "cuda":
        parser.error("the systems benchmark requires CUDA")
    if args.part != "systems":
        for values in (args.methods, args.policies, args.eval_lens):
            if values and len(set(values)) != len(values):
                parser.error("duplicate method, policy or evaluation length")
        if not args.model_path:
            parser.error("recompression requires --model-path")
        if args.suite not in _R6 and not args.data_dir:
            parser.error("external suites require --data-dir")
        if set(args.methods or ()) & set(_SAVED) and not args.saved_routes_json:
            parser.error("b1_symtree and m4_vanilla require --saved-routes-json")
        if args.eval_pairs is not None and (args.eval_pairs < 0 or
                                            (args.eval_pairs == 0 and args.suite != "longmemeval_ku")):
            parser.error("use a positive --eval-pairs or 0 for all KU items")
        if args.reprefill_page_cap is not None and args.reprefill_page_cap < 0:
            parser.error("--reprefill-page-cap must be nonnegative")
        if args.top_k < 0 or min(args.eval_lens or [1]) < 1 or (
                args.max_new_tokens is not None and args.max_new_tokens < 1):
            parser.error("invalid page budget or sequence length")
    report: _Row = {}
    try:
        if args.part != "systems":
            report["recompress"] = _recompress(args, device)
        if args.part != "recompress":
            from hegelkv.v4.track2_triton_offload import benchmark_systems

            with torch.cuda.device(device):
                gc.collect()
                torch.cuda.empty_cache()
                report["systems"] = benchmark_systems(
                    shapes=args.shapes, lengths=args.lengths, top_ks=args.top_ks,
                    hot_slots=args.hot_slots, warmup=args.warmup, steps=args.steps,
                    dtype=_DTYPES[args.dtype],
                )
        report["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        _write_json(args.output_json, report)
    except (OSError, ValueError, ImportError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
