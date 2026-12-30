#!/usr/bin/env python3
"""Emit pinned Wave 1 (2 canary jobs) and Wave 2 (8 remaining jobs) manifests for Option-B."""
import copy
import json
import shlex
from pathlib import Path

BASE = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt/workflow/02_quotient_wormhole")
SRC = BASE / "attachments_turn7/MEIS_T7_Closure_extracted/MEIS_T7_closure/C_init_5.jsonl"
WRAPPER = "/home/erzhu419/mine_code/MEIS_T7_closure/T8b_entry.py"

templates = {}
for line in SRC.read_text().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    seed = int(rec["signature"].split("_s")[-1])
    templates[seed] = rec

assert sorted(templates.keys()) == [301, 302, 303, 304, 305]

def make_job(seed: int, mode: str, tag: str) -> dict:
    x = copy.deepcopy(templates[seed])
    argv = shlex.split(x["cmd"])
    name = f"R3_{tag}_s{seed}"
    new = Path(x["cwd"]) / "hegelkv/runs/quotient_T8b" / name
    old_wrapper_idx = argv.index("/home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py")
    argv[old_wrapper_idx:old_wrapper_idx + 2] = [WRAPPER, mode]

    def setarg(flag, value):
        argv[argv.index(flag) + 1] = str(value)

    setarg("--output-json", new / "result.json")
    setarg("--ckpt-dir", new / "ckpt")
    setarg("--interchange-pairs", 128)
    assert shlex.split(shlex.join(argv)) == argv
    x.update(
        cmd=shlex.join(argv),
        result_dir=str(new),
        local_result_dir=str(new),
        signature=f"MEIS-v3/quotient_T8b/{name}",
        description=f"MEIS-v3 T8b {name}",
        vram=4800,
        est_vram_mb=4800,
        ram_mb=8192,
        allowed_nodes=["jtl110gpu", "jtl110gpu2"],
    )
    return x

wave1 = [
    make_job(301, "V_AK_portal_pure", "VAK_pure"),
    make_job(301, "V_AK_portal_pure_warmup", "VAK_pure_warm"),
]
wave2 = [
    make_job(s, "V_AK_portal_pure", "VAK_pure") for s in (302, 303, 304, 305)
] + [
    make_job(s, "V_AK_portal_pure_warmup", "VAK_pure_warm") for s in (302, 303, 304, 305)
]

for fname, rows in [("T8b_wave1_canary_2.jsonl", wave1), ("T8b_wave2_rest_8.jsonl", wave2)]:
    out = BASE / fname
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {out} ({len(rows)} jobs)")
