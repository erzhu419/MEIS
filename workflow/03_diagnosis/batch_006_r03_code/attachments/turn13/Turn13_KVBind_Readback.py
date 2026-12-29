"""Independent read-only Turn 13 check for MEIS 2fbeee52df8e9633bcefd37151c15d2b26767774.

Run with Python 3.10+ from the repository root, or supply the root as the
only argument. Standard library only. Does not import model or generator
code, access test data, or use the network. Reconciles predictions against
recorded answers and summary metrics. It cannot verify live model execution.
"""
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

PILOT = Path("remapkv/runs/regime2_stage0a/option2b_dualstream_pilots")
DATA = PILOT / "kvbind_stageBplus_s81_v4"
EXPECTED = {
    "kvbind_s81_abl_exch_only.json": "14644a0c090ef95011ff395da5ca7f914dec78a5f7f3431d8889230aefc32b0e",
    "kvbind_s81_abl_no_qdiv.json": "cddf2056a36455319441f4e8f5c4a52121aec0fe918f733737cd2be389999b6d",
    "kvbind_s81_abl_w1.json": "b3ac4448417879e5294791324904d4fd9995b0919e83f5cefd8756a2505d0091",
    "kvbind_s81_b1_remapkv.json": "77fae0f9ba009f844e473c2528573c59b469117565af5a85b88a80d9f9d3d0a4",
    "kvbind_s81_b2_arch_ctrls.json": "e3f1fdf3b1a0adc58a4c58d80043714a6d2ec1842c25afdd725c35db02da40f1",
    "kvbind_s81_b3_gdn_95.json": "cd2b08d23aa5fc880b803d80dc34e53310ff02881a490ce8c667432f00ee5ff1",
    "kvbind_s81_b4_gdn_115.json": "2f040228ad075cd7ea8190726369c67cb682cb2a97dc12a73d6c87ebcc6865ab",
    "kvbind_s81_b5_gdn_75.json": "a7c66e724a985a791da382498918867b1e4f7eec1a8f47f4cc80e9c3fea5ccd0"
}


def check(test, detail):
    if not test:
        raise ValueError(detail)


def panel_metrics(rows, kind):
    pair = kind == "pair"
    counts = collections.Counter()
    for r in rows:
        hits = r["p_nat"] == r["gold_pages"]
        if pair:
            t = sum(x == y for x, y in zip(r["p_nat"], r["gold_pages"], strict=True))
            u = sum(x == r["unrelated_gold_page"] for x in r["p_unrel"])
            counts["bal"] += t + u
            counts["route_paired"] += hits
            counts["route_unrelated"] += u / 2
            counts["changed"] += sum(x != y for x, y in zip(r["p_nat"], r["p_fresh_rerouted"], strict=True))
            hits = hits and u == 2
            check(r["p_nat"][::-1] == r["p_swap"], "swap mismatch")
            check(r["p_zero"][0] == r["p_zero"][1], "state-independent prediction differed")
            counts["route_joint4"] += hits
        else:
            counts["crossed_both_targets_quartet"] += all(
                a[:2] == b[:2] for a, b in zip(r["p_nat"], r["gold_pages"], strict=True))
            counts["crossed_all3_quartet"] += hits
        for endpoint in ("copy", "frozen"):
            pred = r["gen_token_ids"][endpoint]
            if pair:
                ok = (pred["gen_nat"] == r["answer_ids"] and
                      pred["gen_unrel"] == [r["unrelated_answer_ids"]] * 2)
                counts[endpoint + "_gen_joint4"] += ok
            else:
                ok = pred == r["answer_ids"]
                counts[endpoint + "_gen_crossed_all3_quartet"] += ok
            if endpoint == "copy":
                counts["loss"] += hits and not ok
                counts["rescue"] += ok and not hits
    return counts


def reader_diagnostic(rows):
    # Same host, same question, same selected page and same reader imply
    # one distinct request even when it appears in several worlds.
    unique = {}
    for row in rows:
        predictions = row["gen_token_ids"]["copy"]
        if row["kind"] == "pair":
            data = [(row["p_nat"] + row["p_unrel"],
                     row["gold_pages"] + [row["unrelated_gold_page"]] * 2,
                     row["answer_ids"] + [row["unrelated_answer_ids"]] * 2,
                     predictions["gen_nat"] + predictions["gen_unrel"], [0, 0, 1, 1])]
        else:
            data = [(a, b, c, d, [0, 1, 2]) for a, b, c, d in
                    zip(row["p_nat"], row["gold_pages"], row["answer_ids"], predictions, strict=True)]
        for data_row in data:
            for page, gold, y, z, j in zip(*data_row, strict=True):
                if page != gold:
                    continue
                key = (row["prefix_sha256"], row["entities"][j], page)
                check(len(y) == len(z) == 4, "expected four tokens")
                check(unique.setdefault(key, (y, z)) == (y, z), "repeated request disagrees")
    bins = collections.Counter()
    errors = collections.Counter()
    first = collections.Counter()
    for (_, _, page), (y, z) in unique.items():
        bucket = "late" if page >= 108 else "earlier"
        bins[bucket] += 1
        if y != z:
            errors[bucket] += 1
            first[next(i for i, (a, b) in enumerate(zip(y, z), 1) if a != b)] += 1
    print("WY selected 16K", rows[0]["kind"], "distinct correct routes", len(unique),
          "first wrong token", dict(first), "errors/requests",
          {k: (errors[k], bins[k]) for k in ("earlier", "late")})


def main(root):
    docs, panel_count, row_count = {}, 0, 0
    parts = {}
    common = set()
    for name, digest in EXPECTED.items():
        path, = (root / DATA).rglob(name)
        z = gzip.decompress(path.with_name(path.stem + "_examples.jsonl.gz").read_bytes())
        s = json.loads(path.read_bytes())
        check(hashlib.sha256(z).hexdigest() == digest == s["examples_sha256"], name)
        check(s["settings"]["split"] == "dev" and s["settings"]["seed"] == 81, name)
        if "_abl_" not in name:
            common.add(tuple(s[k] for k in ("shared_init_sha256", "cache_sha256",
                       "copy_reader_sha256", "validation_sha256", "presentation_order_sha256")))
        groups = collections.defaultdict(list)
        for line in z.splitlines():
            r = json.loads(line)
            check(r["split"] == "dev", "out-of-scope row")
            length, kind = r["seq_len"], r["kind"]
            groups[r["arm"], r["checkpoint"], length, kind].append(r)
            key = (length, kind, r["index"])
            record = (r["prefix_sha256"], r["gold_pages"], r["answer_ids"], r["entities"],
                      r.get("unrelated_gold_page"), r.get("unrelated_answer_ids"))
            check(docs.setdefault(key, record) == record, "mismatched panel")
        print("\n" + name)
        for arm, run in s["arms"].items():
            hist = run["train"]
            below = sum(d["ce"] < ((2-d["n_crossed"])*math.log(2) + d["n_crossed"]*math.log(3))/2
                        for d in hist)
            print(arm, "best step", run["best"]["step"], "below mixed blind bound",
                  below, "/", len(hist), "crossed optimizer draws", sum(x["n_crossed"] for x in hist))
        for (arm, ck, length, kind), rows in sorted(groups.items()):
            pair = kind == "pair"
            run = s["arms"][arm]
            key = ("best_" if ck == "best" else "") + ("eval_" if pair else "crossed_") + str(length//1024) + "k"
            panel = run[key]
            n = len(rows)
            check(n == panel["n_pairs" if pair else "n_quartets"] and
                  sorted(r["index"] for r in rows) == list(range(n)), key)
            check(panel["checkpoint_sha256"] == run[ck]["sha256"] and panel["prefix_kv_immutable"], key)
            c = panel_metrics(rows, kind)
            for field, count in c.items():
                if field not in ("bal", "loss", "rescue", "changed"):
                    check(count / n == panel[field], (name, arm, key, field))
            rkey = "route_joint4" if pair else "crossed_all3_quartet"
            gkey = "joint4" if pair else "crossed_all3_quartet"
            print(arm, ck, length, kind, "n", n, "route/copy/frozen",
                  c[rkey], c["copy_gen_"+gkey], c["frozen_gen_"+gkey],
                  "copy losses/rescues", c["loss"], c["rescue"],
                  f"balanced {c['bal']}/{4*n}  reroute changes {c['changed']}/{2*n}"
                  if pair else f"both {c['crossed_both_targets_quartet']}/{n}")
            if name == "kvbind_s81_b1_remapkv.json" and (arm, ck, length) == ("a4_wy", "best", 16384):
                parts[kind] = rows
            panel_count += 1
            row_count += n
    check(len(common) == 1, "main run manifest mismatch")
    check((panel_count, row_count, len(docs)) == (82, 6336, 288), "incomplete archive")
    print("\nReconciled", panel_count, "panels,", row_count, "rows,", len(docs), "distinct panel items.")
    for kind in ("pair", "crossed"):
        reader_diagnostic(parts[kind])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd())
