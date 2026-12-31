#!/usr/bin/env bash
set -euo pipefail
BASE="/home/erzhu419/mine_code/MEIS/.meis_v4_wt/workflow/03_meis_v4"
python3 - <<'PY'
import json
from pathlib import Path
base = Path("/home/erzhu419/mine_code/MEIS/.meis_v4_wt/workflow/03_meis_v4")
src = (base / "wave1_full_matrix.jsonl").read_text(encoding="utf-8").splitlines()
t1_t3, t2 = [], []
for line in src:
    if not line.strip():
        continue
    rec = json.loads(line)
    if "/t2a_" in rec["signature"] or "/t2b_" in rec["signature"]:
        t2.append(line)
    else:
        t1_t3.append(line)
(base / "wave1_t1_t3_matrix.jsonl").write_text("\n".join(t1_t3) + "\n", encoding="utf-8")
(base / "wave1_t2_matrix_v1.jsonl").write_text("\n".join(t2) + "\n", encoding="utf-8")
print(f"Split: t1_t3={len(t1_t3)}, t2={len(t2)}")
PY
SCHED="$HOME/.claude/skills/scheduler/scheduler.py"
python3 "$SCHED" submit-jsonl --file "$BASE/wave1_t1_t3_matrix.jsonl" --trusted
python3 "$SCHED" dispatch
echo "=== T1/T3A/T3B MATRIX DISPATCHED ==="
