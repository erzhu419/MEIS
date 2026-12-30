#!/usr/bin/env python3
import glob
import json
import math
from collections import defaultdict

def ms(vals):
    n = len(vals)
    m = sum(vals) / n
    if n < 2:
        return m, 0.0
    return m, math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1))

root = "/home/erzhu419/mine_code/MEIS"

print("========== R6-v4 REAL FROZEN Qwen2.5-1.5B-Instruct (6 arms x 3 seeds, eval_pairs=64) ==========")
r6_paths = sorted(glob.glob(f"{root}/hegelkv/runs/wave5/R6v4_confirm/*/result.json"))
print(f"Found {len(r6_paths)} / 18 R6v4_confirm JSONs")
r6g = defaultdict(list)
for p in r6_paths:
    d = json.load(open(p))
    arm = p.split('/')[-2].rsplit('_s', 1)[0]
    r6g[arm].append((p.split('/')[-2], d))

for L in ('4096', '16384'):
    print(f"\n--- R6-v4 L={L} ---")
    print(f"{'arm':15s} {'n':>2s} {'paired_acc':>14s} {'switch':>13s} {'reaff':>7s} {'revise':>7s} {'unrel':>7s} {'copy':>7s} {'exact':>7s} {'j_rt':>6s} {'hop':>6s} {'margin':>8s} {'lat_ms':>7s} {'vram_gb':>7s}")
    for arm in ('b0_flat', 'b1_symtree', 'm2_hegel', 'm4_vanilla', 'm4_hegel', 'm4_hegel_eucl'):
        items = r6g.get(arm, [])
        if not items:
            continue
        ds = [d for _, d in items]
        ev = [d['eval_results'][L] for d in ds]
        pa, pas = ms([m['paired_route_acc'] for m in ev])
        sw, sws = ms([m['paired_switch_rate'] for m in ev])
        ra = ms([m['reaffirm_final_acc'] for m in ev])[0]
        rv = ms([m['revise_final_acc'] for m in ev])[0]
        un = ms([m['unrelated_ctrl_acc'] for m in ev])[0]
        cp = ms([m['copy_route_acc'] for m in ev])[0]
        ex = ms([m['route_exact_acc'] for m in ev])[0]
        jr = ms([m['joint_route_peak'] for m in ev])[0]
        hp = ms([m['hop_rate'] for m in ev])[0]
        mgs = [m['correct_vs_stale_margin'] for m in ev if m['correct_vs_stale_margin'] is not None]
        mg = f"{ms(mgs)[0]:+7.2f}" if mgs else "   None"
        lt = ms([m['mean_latency_ms'] for m in ev])[0]
        vr = ms([d['peak_vram_bytes'] / 1e9 for d in ds])[0]
        print(
            f"{arm:15s} {len(ds):2d} {pa*100:5.2f}±{pas*100:5.2f}% {sw*100:5.2f}±{sws*100:4.2f}% "
            f"{ra*100:6.2f}% {rv*100:6.2f}% {un*100:6.2f}% {cp*100:6.2f}% {ex*100:6.2f}% "
            f"{jr:6.1f} {hp:6.3f} {mg:>8s} {lt:7.2f} {vr:7.2f}"
        )

print("\n--- R6-v4 per-seed diagnostics ---")
for arm in ('b0_flat', 'b1_symtree', 'm2_hegel', 'm4_vanilla', 'm4_hegel', 'm4_hegel_eucl'):
    for name, d in sorted(r6g.get(arm, [])):
        m4, m16 = d['eval_results']['4096'], d['eval_results']['16384']
        print(
            f"  {name:18s} 4K={m4['paired_route_acc']*100:6.2f}% 16K={m16['paired_route_acc']*100:6.2f}% "
            f"aux_ce={d.get('last_aux_ce', -1):.4f} alpha={d.get('mean_alpha_live', -1):.4f} "
            f"loss={d['last_loss']:.4f} hop16={m16['hop_rate']:.3f} j16={m16['joint_route_peak']:.0f} "
            f"sec={d['train_sec']+d['eval_sec']:.0f}s"
        )

print("\n========== ES_confirm (6 arms x 3 seeds, eval_pairs=256 test) ==========")
es_paths = sorted(glob.glob(f"{root}/hegelkv/runs/wave5/ES_confirm/*/result.json"))
print(f"Found {len(es_paths)} / 18 ES_confirm JSONs")
esg = defaultdict(list)
for p in es_paths:
    d = json.load(open(p))
    arm = p.split('/')[-2].rsplit('_s', 1)[0]
    esg[arm].append((p.split('/')[-2], d))

print("\n--- ES_confirm per-seed breakdown (16384) ---")
for arm in ('b0_flat', 'b1_symtree', 'm2_hegel_nostop', 'm2_vanilla', 'm4_vanilla', 'm2_hegel'):
    for name, d in sorted(esg.get(arm, [])):
        m = d['eval_results']['16384']['r1']
        print(
            f"  {name:22s} acc={m['accuracy']*100:5.2f}% pub={m['public_accuracy']*100:5.2f}% priv={m['private_accuracy']*100:5.2f}% "
            f"stop0={m['early_stop_by_slice']['0']*100:5.1f}% stop2={m['early_stop_by_slice']['2']*100:5.1f}% "
            f"sel={m['early_stop_selectivity']:+.3f} depth0={m['depth_by_slice']['0']:.2f} depth3={m['depth_by_slice']['3']:.2f} "
            f"leaf0={m['leaf_reads_by_slice']['0']*100:5.1f}% nodes={m['mean_nodes_visited']:.1f} tok={m['mean_tokens_read']:.1f}"
        )
