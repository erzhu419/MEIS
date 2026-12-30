#!/usr/bin/env python3
import glob
import json
import math
from collections import defaultdict

def mean_std(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    v = sum((x - m) ** 2 for x in vals) / (n - 1)
    return m, math.sqrt(v)

print("=== ES_confirm (6 arms x 3 seeds, eval_pairs=256 test) ===")
es_paths = sorted(glob.glob('/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave5/ES_confirm/*/result.json'))
print(f"Found {len(es_paths)} / 18 ES_confirm JSONs")
groups = defaultdict(list)
for p in es_paths:
    d = json.load(open(p))
    name = p.split('/')[-2]
    arm = name.rsplit('_s', 1)[0]
    groups[arm].append(d)

for L in ('4096', '16384'):
    print(f"\n--- ES_confirm L={L} ---")
    print(f"{'arm':16s} {'n':>2s} {'acc':>13s} {'pub':>13s} {'priv':>13s} {'sl0_acc':>7s} {'sl2_acc':>7s} {'stop0':>13s} {'stop1':>6s} {'stop2':>6s} {'stop3':>6s} {'sel':>7s} {'depth0':>6s} {'depth3':>6s} {'leaf0':>6s} {'nodes':>6s} {'tok':>6s}")
    for arm in ('b0_flat', 'b1_symtree', 'm2_hegel_nostop', 'm2_vanilla', 'm4_vanilla', 'm2_hegel'):
        ds = groups.get(arm, [])
        if not ds:
            continue
        ms = [d['eval_results'][L]['r1'] for d in ds]
        acc_m, acc_s = mean_std([m['accuracy'] for m in ms])
        pub_m, pub_s = mean_std([m['public_accuracy'] for m in ms])
        priv_m, priv_s = mean_std([m['private_accuracy'] for m in ms])
        sl0_a = mean_std([m['slice_accuracy']['0'] for m in ms])[0]
        sl2_a = mean_std([m['slice_accuracy']['2'] for m in ms])[0]
        s0_m, s0_s = mean_std([m['early_stop_by_slice']['0'] for m in ms])
        s1 = mean_std([m['early_stop_by_slice']['1'] for m in ms])[0]
        s2 = mean_std([m['early_stop_by_slice']['2'] for m in ms])[0]
        s3 = mean_std([m['early_stop_by_slice']['3'] for m in ms])[0]
        sel = mean_std([m.get('early_stop_selectivity', 0.0) for m in ms])[0]
        d0 = mean_std([m['depth_by_slice']['0'] for m in ms])[0]
        d3 = mean_std([m['depth_by_slice']['3'] for m in ms])[0]
        l0 = mean_std([m['leaf_reads_by_slice']['0'] for m in ms])[0]
        nodes = mean_std([m['mean_nodes_visited'] for m in ms])[0]
        tok = mean_std([m['mean_tokens_read'] for m in ms])[0]
        print(
            f"{arm:16s} {len(ds):2d} {acc_m*100:5.2f}±{acc_s*100:4.2f}% "
            f"{pub_m*100:5.2f}±{pub_s*100:4.2f}% {priv_m*100:5.2f}±{priv_s*100:4.2f}% "
            f"{sl0_a*100:6.2f}% {sl2_a*100:6.2f}% "
            f"{s0_m*100:5.1f}±{s0_s*100:4.1f}% {s1*100:5.1f}% {s2*100:5.1f}% {s3*100:5.1f}% "
            f"{sel:+6.3f} {d0:6.2f} {d3:6.2f} {l0*100:5.1f}% {nodes:6.1f} {tok:6.1f}"
        )

print("\n=== R6v4_confirm progress ===")
r6_paths = sorted(glob.glob('/home/erzhu419/mine_code/MEIS/hegelkv/runs/wave5/R6v4_confirm/*/result.json'))
print(f"Found {len(r6_paths)} / 18 R6v4_confirm JSONs")
rg = defaultdict(list)
for p in r6_paths:
    d = json.load(open(p))
    name = p.split('/')[-2]
    arm = name.rsplit('_s', 1)[0]
    rg[arm].append(d)
for arm in ('b0_flat', 'b1_symtree', 'm2_hegel', 'm4_vanilla', 'm4_hegel', 'm4_hegel_eucl'):
    ds = rg.get(arm, [])
    if not ds:
        continue
    for L in ('4096', '16384'):
        ms = [d['eval_results'][L] for d in ds]
        pa, pas = mean_std([m['paired_route_acc'] for m in ms])
        sw = mean_std([m['paired_switch_rate'] for m in ms])[0]
        un = mean_std([m['unrelated_ctrl_acc'] for m in ms])[0]
        cp = mean_std([m['copy_route_acc'] for m in ms])[0]
        jr = mean_std([m['joint_route_peak'] for m in ms])[0]
        print(f"  {arm:15s} n={len(ds)} L={L:5s} pair={pa*100:5.2f}±{pas*100:4.2f}% sw={sw*100:5.1f}% unrel={un*100:5.1f}% copy={cp*100:5.1f}% j_rt={jr:5.1f}")
