"""Apples-to-apples causal stale-eviction ceiling diagnostic v2 on LongMemEval-KU.

Measures four surgical conditions across two shared prefills (state_full & state_evict)
under the identical ChatML prompt, SparseQwenEngine, and frozen score_longmemeval_item:
  1. oracle_latest_span_d2: forced_pages=latest_remote, dense_early_layers=2
  2. oracle_latest_session_d2: forced_pages=full latest evidence session, dense_early_layers=2
  3. snapkv_k16_evict_earlier: snapkv (K=16, d=0, obs=32) with earlier stale pages excluded
  4. quest_hiertree_k16_evict_earlier: quest_hiertree (K=16, d=2) with earlier stale pages excluded
"""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import torch

from hegelkv.sota_bench.datasets import load_longmemeval_ku_items
from hegelkv.sota_bench.metrics import aggregate_records, score_longmemeval_item
from hegelkv.sota_bench.run_sota_eval import _load_model
from hegelkv.sota_bench.sparse_qwen import SparseQwenEngine
from hegelkv.train_eval import _commit_sha, _write_json


CONDITIONS = (
    "oracle_latest_span_d2",
    "oracle_latest_session_d2",
    "snapkv_k16_evict_earlier",
    "quest_hiertree_k16_evict_earlier",
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True)
    p.add_argument("--data-path", required=True)
    p.add_argument("--seq-len", type=int, required=True)
    p.add_argument("--out-json", required=True)
    p.add_argument("--amp", default="bf16", choices=("none", "bf16", "fp16"))
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--page-size", type=int, default=64)
    p.add_argument("--local-window", type=int, default=512)
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _score_condition(result, item) -> dict:
    scores = score_longmemeval_item(
        result.text,
        item.gold_answer,
        result.selected_pages_union,
        item.latest_evidence_pages,
        item.earlier_evidence_pages,
    )
    return {
        "text": result.text,
        "token_ids": result.token_ids,
        "ans_substr": bool(scores["ans_substr"]),
        "ans_substr_num": bool(scores["ans_substr_num"]),
        "token_f1": float(scores["token_f1"]),
        "token_recall": float(scores["token_recall"]),
        "latest_evidence_recall": bool(scores["latest_evidence_recall"]),
        "all_evidence_recall": float(scores["all_evidence_recall"]),
        "stale_only_hit": bool(scores["stale_only_hit"]),
        "j_rt": float(result.j_rt),
        "decode_ms_per_tok": float(result.decode_ms_per_tok),
        "prefill_ms": float(result.prefill_ms),
        "peak_vram_mb": float(result.peak_vram_mb),
    }


def main() -> None:
    args = _parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    t0 = perf_counter()
    tokenizer, model = _load_model(args.model_path, device, args.amp)
    engine = SparseQwenEngine(
        model,
        tokenizer=tokenizer,
        page_size=args.page_size,
        local_window=args.local_window,
        sink_pages=1,
    )

    skipped: list[str] = []
    items = load_longmemeval_ku_items(
        args.data_path,
        tokenizer,
        args.seq_len,
        max_items=args.max_items or None,
        page_size=args.page_size,
        local_window=args.local_window,
        skipped=skipped,
        prompt_mode="chat",
    )
    total = len(items)
    print(f"[diag_lme_oracle_ceiling_v2] seq_len={args.seq_len} n_items={total} skipped={len(skipped)} device={device}")

    records = []
    per_cond_rows: dict[str, list[dict]] = {c: [] for c in CONDITIONS}

    for idx, item in enumerate(items, 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        state_full = engine.prefill_prefix(item.prefix_ids)
        n_remote = state_full.n_remote
        latest_remote = sorted(p for p in item.latest_evidence_pages if 0 < p < n_remote)
        earlier_remote = sorted(p for p in item.earlier_evidence_pages if 0 < p < n_remote)
        earlier_set = set(earlier_remote)
        lo_s, hi_s = item.evidence_spans[-1]
        latest_sess_pages = sorted(
            p for p in range(lo_s // args.page_size, (hi_s - 1) // args.page_size + 1)
            if 0 < p < n_remote and p not in earlier_set
        )

        res_lat_d2 = engine.generate(
            state_full,
            item.question_ids,
            method="forced_pages",
            forced_pages=latest_remote,
            top_k=len(latest_remote),
            max_new_tokens=args.max_new_tokens,
            dense_early_layers=2,
        )
        res_sess_d2 = engine.generate(
            state_full,
            item.question_ids,
            method="forced_pages",
            forced_pages=latest_sess_pages,
            top_k=len(latest_sess_pages),
            max_new_tokens=args.max_new_tokens,
            dense_early_layers=2,
        )
        del state_full

        state_evict = engine.prefill_prefix(item.prefix_ids, excluded_pages=earlier_set)
        res_snap = engine.generate(
            state_evict,
            item.question_ids,
            method="snapkv",
            top_k=16,
            max_new_tokens=args.max_new_tokens,
            dense_early_layers=0,
            obs_window=32,
        )
        res_qh = engine.generate(
            state_evict,
            item.question_ids,
            method="quest_hiertree",
            top_k=16,
            max_new_tokens=args.max_new_tokens,
            dense_early_layers=2,
        )
        del state_evict

        cond_scores = {
            "oracle_latest_span_d2": _score_condition(res_lat_d2, item),
            "oracle_latest_session_d2": _score_condition(res_sess_d2, item),
            "snapkv_k16_evict_earlier": _score_condition(res_snap, item),
            "quest_hiertree_k16_evict_earlier": _score_condition(res_qh, item),
        }
        for c in CONDITIONS:
            per_cond_rows[c].append(cond_scores[c])

        records.append({
            "question_id": item.question_id,
            "gold_answer": item.gold_answer,
            "prefix_len": len(item.prefix_ids),
            "n_remote": n_remote,
            "n_latest_pages": len(latest_remote),
            "n_latest_session_pages": len(latest_sess_pages),
            "n_earlier_pages": len(earlier_remote),
            "evidence_in_local_window": bool(item.evidence_in_local_window),
            **cond_scores,
        })

        if device.type == "cuda":
            torch.cuda.empty_cache()

        if idx % 5 == 0 or idx == total:
            print(f'SCHEDULEURM_PROGRESS {{"current": {idx}, "total": {total}, "unit": "item"}}', flush=True)

    metric_keys = (
        "ans_substr", "ans_substr_num", "token_f1", "token_recall",
        "latest_evidence_recall", "all_evidence_recall", "stale_only_hit",
    )
    summary = {}
    for c in CONDITIONS:
        agg = aggregate_records(per_cond_rows[c], metric_keys)
        agg["max_peak_vram_mb"] = max((r["peak_vram_mb"] for r in per_cond_rows[c]), default=0.0)
        agg["mean_j_rt"] = sum(r["j_rt"] for r in per_cond_rows[c]) / max(1, len(per_cond_rows[c]))
        agg["mean_decode_ms_per_tok"] = sum(r["decode_ms_per_tok"] for r in per_cond_rows[c]) / max(1, len(per_cond_rows[c]))
        agg["mean_prefill_ms"] = sum(r["prefill_ms"] for r in per_cond_rows[c]) / max(1, len(per_cond_rows[c]))
        summary[c] = agg

    avg_latest_pg = sum(r["n_latest_pages"] for r in records) / max(1, len(records))
    avg_sess_pg = sum(r["n_latest_session_pages"] for r in records) / max(1, len(records))
    avg_earlier_pg = sum(r["n_earlier_pages"] for r in records) / max(1, len(records))
    elapsed = perf_counter() - t0
    payload = {
        "benchmark": "longmemeval_ku_oracle_ceiling_v2",
        "seq_len": args.seq_len,
        "prompt_mode": "chat",
        "amp": args.amp,
        "page_size": args.page_size,
        "local_window": args.local_window,
        "max_new_tokens": args.max_new_tokens,
        "commit_sha": _commit_sha(),
        "n_items": total,
        "skipped_question_ids": skipped,
        "mean_n_latest_pages": avg_latest_pg,
        "mean_n_latest_session_pages": avg_sess_pg,
        "mean_n_earlier_pages": avg_earlier_pg,
        "elapsed_sec": elapsed,
        "summary": summary,
        "records": records,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out_path, payload)

    print(f"[diag_lme_oracle_ceiling_v2] DONE seq_len={args.seq_len} n={total} elapsed={elapsed:.1f}s")
    for c in CONDITIONS:
        s = summary[c]
        print(
            f"  {c:34s} Substr={100*s['ans_substr']:5.2f}% SubNum={100*s['ans_substr_num']:5.2f}% "
            f"F1={s['token_f1']:.3f} Rec={s['token_recall']:.3f} j_rt={s['mean_j_rt']:.1f} vram={s['max_peak_vram_mb']:.0f}MB"
        )


if __name__ == "__main__":
    main()
