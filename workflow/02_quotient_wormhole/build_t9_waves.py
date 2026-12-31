#!/usr/bin/env python3
"""Build Turn-9 reviewer-proof pack manifests (11 jobs: 3 canary + 8 wave 2)."""
import copy
import json
import shlex
from pathlib import Path

BASE = Path("/home/erzhu419/mine_code/MEIS/.meis_v3_quotient_wt/workflow/02_quotient_wormhole")
C_SRC = BASE / "attachments_turn7/MEIS_T7_Closure_extracted/MEIS_T7_closure/C_init_5.jsonl"
P_SRC = BASE / "portal_verify_22.jsonl"
WRAPPER = "/home/erzhu419/mine_code/MEIS_T7_closure/T9_entry.py"

r3_templates = {}
for line in C_SRC.read_text().splitlines():
    if line.strip():
        rec = json.loads(line)
        r3_templates[int(rec["signature"].split("_s")[-1])] = rec

r4_template = None
r6_templates = {}
for line in P_SRC.read_text().splitlines():
    if not line.strip():
        continue
    rec = json.loads(line)
    sig = rec["signature"]
    if sig.endswith("R4_m4_quotient_portal_s301"):
        r4_template = rec
    elif "R6v4_opt1_m4_quotient_portal_s" in sig and "sham" not in sig:
        r6_templates[int(sig.split("_s")[-1])] = rec

assert sorted(r3_templates.keys()) == [301, 302, 303, 304, 305]
assert r4_template is not None
assert sorted(r6_templates.keys()) == [1, 2, 3]


def setarg(argv, flag, value):
    argv[argv.index(flag) + 1] = str(value)


def make_r3_sham(seed: int) -> dict:
    x = copy.deepcopy(r3_templates[seed])
    argv = shlex.split(x["cmd"])
    name = f"R3_VAK_pure_sham_s{seed}"
    new = Path(x["cwd"]) / "hegelkv/runs/quotient_T9" / name
    i = argv.index("/home/erzhu419/mine_code/MEIS_T7_closure/T7_entry.py")
    argv[i:i + 2] = [WRAPPER, "R3_VAK_pure_sham"]
    setarg(argv, "--output-json", new / "result.json")
    setarg(argv, "--ckpt-dir", new / "ckpt")
    setarg(argv, "--interchange-pairs", 128)
    assert shlex.split(shlex.join(argv)) == argv
    x.update(
        cmd=shlex.join(argv),
        result_dir=str(new),
        local_result_dir=str(new),
        signature=f"MEIS-v3/quotient_T9/{name}",
        description=f"MEIS-v3 T9 {name}",
        vram=4800, est_vram_mb=4800, ram_mb=8192,
        allowed_nodes=["jtl110gpu", "jtl110gpu2"],
    )
    return x


def make_r4_pure(seed: int) -> dict:
    x = copy.deepcopy(r4_template)
    argv = shlex.split(x["cmd"])
    name = f"R4_VAK_pure_s{seed}"
    new = Path(x["cwd"]) / "hegelkv/runs/quotient_T9" / name
    i = argv.index("-m")
    assert argv[i + 1] == "hegelkv.train_eval"
    argv[i:i + 2] = [WRAPPER, "R4_VAK_pure"]
    setarg(argv, "--arm", "m4_vanilla")
    setarg(argv, "--seed", seed)
    setarg(argv, "--output-json", new / "result.json")
    setarg(argv, "--ckpt-dir", new / "ckpt")
    assert shlex.split(shlex.join(argv)) == argv
    x.update(
        cmd=shlex.join(argv),
        result_dir=str(new),
        local_result_dir=str(new),
        signature=f"MEIS-v3/quotient_T9/{name}",
        description=f"MEIS-v3 T9 {name}",
        vram=1800, est_vram_mb=1800, ram_mb=4096,
        allowed_nodes=["jtl110gpu", "jtl110gpu2"],
    )
    return x


def make_r6_pure(seed: int) -> dict:
    x = copy.deepcopy(r6_templates[seed])
    argv = shlex.split(x["cmd"])
    name = f"R6v4_opt1_VAK_pure_s{seed}"
    new = Path(x["cwd"]) / "hegelkv/runs/quotient_T9" / name
    i = argv.index("-m")
    assert argv[i + 1] == "hegelkv.r6_qwen_adapter"
    argv[i:i + 2] = [WRAPPER, "R6_VAK_pure"]
    setarg(argv, "--arm", "m4_vanilla")
    setarg(argv, "--output-json", new / "result.json")
    assert shlex.split(shlex.join(argv)) == argv
    x.update(
        cmd=shlex.join(argv),
        result_dir=str(new),
        local_result_dir=str(new),
        signature=f"MEIS-v3/quotient_T9/{name}",
        description=f"MEIS-v3 T9 {name}",
        vram=5200, est_vram_mb=5200, ram_mb=12288,
        allowed_nodes=["jtl110gpu", "jtl110gpu2"],
    )
    return x


wave1 = [make_r3_sham(301), make_r4_pure(301), make_r6_pure(1)]
wave2 = [make_r3_sham(s) for s in (302, 303, 304, 305)] + [make_r4_pure(s) for s in (302, 303)] + [make_r6_pure(s) for s in (2, 3)]

for fname, rows in [("T9_wave1_canary_3.jsonl", wave1), ("T9_wave2_rest_8.jsonl", wave2)]:
    out = BASE / fname
    with out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {out} ({len(rows)} jobs)")
