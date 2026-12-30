#!/usr/bin/env python3
"""Build pinned Wave 1 and Wave 2 Turn-7 manifests verbatim from extracted JSONLs."""
import json
from pathlib import Path

BASE = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt/workflow/02_quotient_wormhole")
SRC = BASE / "attachments_turn7/MEIS_T7_Closure_extracted/MEIS_T7_closure"

HOST_PIN = {
    "R3_replay_s301": ["jtl110gpu"],
    "R3_replay_s302": ["jtl110gpu2"],
    "R3_replay_s303": ["jtl110gpu"],
    "R3_replay_s304": ["jtl110gpu"],
    "R3_replay_s305": ["jtl110gpu2"],
}

rows = {}
for fname in ("A_replay_5.jsonl", "B_controls_4.jsonl", "C_init_5.jsonl"):
    for line in (SRC / fname).read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = rec["signature"].split("/")[-1]
        assert key not in rows, f"duplicate key {key}"
        if key in HOST_PIN:
            rec["allowed_nodes"] = HOST_PIN[key]
        rows[key] = rec

assert len(rows) == 14, len(rows)

wave1_keys = [
    "R3_replay_s303",
    "R3_V_AK_s301",
    "R3_OFF_s304",
    "R3_OFF_s305",
    "R3_sham_s304",
    "R3_sham_s305",
]
wave2_keys = [
    "R3_replay_s301",
    "R3_replay_s304",
    "R3_replay_s302",
    "R3_replay_s305",
    "R3_V_AK_s302",
    "R3_V_AK_s303",
    "R3_V_AK_s304",
    "R3_V_AK_s305",
]
assert set(wave1_keys) | set(wave2_keys) == set(rows.keys())
assert not (set(wave1_keys) & set(wave2_keys))

for name, keys in [("T7_wave1_canary_6.jsonl", wave1_keys), ("T7_wave2_rest_8.jsonl", wave2_keys)]:
    out = BASE / name
    with out.open("w") as f:
        for k in keys:
            f.write(json.dumps(rows[k]) + "\n")
    print(f"Wrote {out} ({len(keys)} jobs)")
