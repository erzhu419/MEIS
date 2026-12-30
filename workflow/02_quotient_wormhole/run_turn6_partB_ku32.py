#!/usr/bin/env python3
"""Part B — Turn-6 zero-GPU readback: 3B KU 32-token truncation & frozen-scorer re-score.

Runs on remote host with CUDA_VISIBLE_DEVICES="" (CPU only).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, "/home/erzhu419/mine_code/MEIS")
from hegelkv.sota_bench.metrics import score_longmemeval_item


def main() -> None:
    model_path = "/home/erzhu419/models/Qwen2.5-3B-Instruct"
    data_path = Path("/home/erzhu419/datasets/sota_bench/longmemeval_s_cleaned.json")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    raw = json.loads(data_path.read_text())
    answers = {str(item["question_id"]): item["answer"] for item in raw}
    eos = tokenizer.eos_token_id
    stops = {eos} if isinstance(eos, int) else set(eos or ())

    def decode_ids(ids: list[int]) -> str:
        # Match diag_qwen3b_ceiling.py:290-293 verbatim
        if hasattr(tokenizer, "all_special_ids"):
            return tokenizer.decode(ids, skip_special_tokens=True)
        return tokenizer.decode([t for t in ids if t not in stops])

    out = {}
    for label, path in [
        ("ku_8k", Path("/tmp/qwen3b_ku_8k_items.jsonl")),
        ("ku_16k", Path("/tmp/qwen3b_ku_16k_items.jsonl")),
    ]:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        by_arm = defaultdict(list)
        repro_mismatches_hit = 0
        repro_mismatches_f1 = 0
        for r in rows:
            tids = r["token_ids"]
            if isinstance(tids, str):
                tids = json.loads(tids)
            gold = answers[str(r["question_id"])]
            full_text = decode_ids(tids)
            s_full = score_longmemeval_item(full_text, gold, [], set(), set())
            if bool(s_full["ans_substr_num"]) != bool(r["scores"]["ans_substr_num"]):
                repro_mismatches_hit += 1
            if abs(float(s_full["token_f1"]) - float(r["scores"]["token_f1"])) > 1e-9:
                repro_mismatches_f1 += 1

            t32 = tids[:32]
            text32 = decode_ids(t32)
            s32 = score_longmemeval_item(text32, gold, [], set(), set())
            by_arm[r["arm"]].append(dict(
                qid=r["question_id"],
                n_tok=len(tids),
                truncated=len(tids) > 32,
                hit64=bool(r["scores"]["ans_substr_num"]),
                f1_64=float(r["scores"]["token_f1"]),
                hit32=bool(s32["ans_substr_num"]),
                f1_32=float(s32["token_f1"]),
            ))
        arms_out = {}
        for arm in ("full_kv", "S", "Q", "Oold", "Orole_replay_k16"):
            xs = by_arm[arm]
            n = len(xs)
            h64 = sum(x["hit64"] for x in xs)
            h32 = sum(x["hit32"] for x in xs)
            f64 = sum(x["f1_64"] for x in xs) / n
            f32 = sum(x["f1_32"] for x in xs) / n
            trunc = sum(x["truncated"] for x in xs)
            gains = sum(x["hit32"] and not x["hit64"] for x in xs)
            losses = sum(x["hit64"] and not x["hit32"] for x in xs)
            arms_out[arm] = dict(
                n=n,
                hit64=h64,
                f1_64=f64,
                truncated_n=trunc,
                truncated_pct=100.0 * trunc / n,
                hit32=h32,
                f1_32=f32,
                delta_hits=h32 - h64,
                gains=gains,
                losses=losses,
                delta_f1=f32 - f64,
            )
        out[label] = dict(
            n_rows=len(rows),
            repro_mismatches_hit=repro_mismatches_hit,
            repro_mismatches_f1=repro_mismatches_f1,
            arms=arms_out,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
