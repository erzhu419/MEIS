#!/usr/bin/env bash
set -euo pipefail

MAIN="/home/erzhu419/mine_code/MEIS"
V4="$MAIN/.meis_v4_wt"

echo "=== 1. Merge Cycle-1 fix branches into meis-v4-deep-exploration ==="
for br in v4/track1-asym-portal v4/track2-systems v4/track3a-pde-m1; do
  echo "Merging $br..."
  git -C "$V4" merge --no-edit "$br"
done

echo "=== 2. Verify 0 diff on ALL protected paths vs 744ff24 ==="
PROT_DIFF=$(git -C "$V4" diff --stat 744ff24..HEAD -- \
  remapkv/ paper/ paper1/ paper3/ paper_unified/ \
  phase0_smoke_test/ phase1_mvp/ phase2_prior_library/ phase3_embedding/ phase4_structure/ phase5_evaluation/ \
  hegelkv/interface.py hegelkv/__init__.py hegelkv/modules/ hegelkv/quotient/ hegelkv/sota_bench/ \
  hegelkv/executor.py hegelkv/train_eval.py hegelkv/r6_qwen_adapter.py)
if [ -n "$PROT_DIFF" ]; then
  echo "FATAL: protected diff is NON-EMPTY:"
  echo "$PROT_DIFF"
  exit 1
fi
echo "Protected boundary check PASSED (0 diff vs 744ff24)."

echo "=== 3. Commit audit reports/fix prompts & push ==="
git -C "$V4" add \
  workflow/03_meis_v4/prompts/fix_t1_p1.md \
  workflow/03_meis_v4/prompts/fix_t2_p1.md \
  workflow/03_meis_v4/prompts/fix_t3a_cycle1.md \
  workflow/03_meis_v4/prompts/tierL_wave1_reverify.md \
  workflow/03_meis_v4/reports/01_tierL_wave1_audit.md \
  workflow/03_meis_v4/merge_cycle1_and_sync.sh 2>/dev/null || true
if ! git -C "$V4" diff --cached --quiet; then
  git -C "$V4" commit -m "v4: record Tier-L audit and Cycle-1 fix prompts"
fi
git -C "$V4" push origin meis-v4-deep-exploration
SHA=$(git -C "$V4" rev-parse HEAD)
echo "PUSHED_HEAD=$SHA"

echo "=== 4. Archive-sync to jtl110gpu, jtl110gpu2, jtl311linux ==="
TMP_TAR="/tmp/meis_v4_${SHA:0:8}.tar.gz"
git -C "$V4" archive --format=tar.gz -o "$TMP_TAR" "$SHA"
for h in jtl110gpu jtl110gpu2 jtl311linux; do
  echo "--- SYNC $h ---"
  ssh -n -o ConnectTimeout=10 "$h" "mkdir -p /home/erzhu419/mine_code/MEIS_v4 && rm -rf /home/erzhu419/mine_code/MEIS_v4/hegelkv/v4 /home/erzhu419/mine_code/MEIS_v4/hegelkv/tests/test_v4_*.py"
  scp -q "$TMP_TAR" "$h:/tmp/meis_v4_sync.tar.gz"
  ssh -n -o ConnectTimeout=10 "$h" "
    set -euo pipefail
    tar -xzf /tmp/meis_v4_sync.tar.gz -C /home/erzhu419/mine_code/MEIS_v4
    rm -f /tmp/meis_v4_sync.tar.gz
    echo '$SHA' > /home/erzhu419/mine_code/MEIS_v4/.MEIS_V4_SHA
    echo HOST=$h SYNCED_SHA=\$(cat /home/erzhu419/mine_code/MEIS_v4/.MEIS_V4_SHA)
  "
done
rm -f "$TMP_TAR"

echo "=== 5. Run CUDA pytest on jtl311linux (tracks 1, 3a, 3b + track2 CPU/FP32) ==="
ssh -n -o ConnectTimeout=15 jtl311linux '
  set -euo pipefail
  cd /home/erzhu419/mine_code/MEIS_v4
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/erzhu419/mine_code/MEIS_v4 \
    /home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python -m pytest -q \
    hegelkv/tests/test_v4_track1.py \
    hegelkv/tests/test_v4_track3a.py \
    hegelkv/tests/test_v4_track3b.py
'

echo "=== 6. Run SM86 BF16 Triton + Track 2 verification on jtl110gpu ==="
ssh -n -o ConnectTimeout=15 jtl110gpu '
  set -euo pipefail
  cd /home/erzhu419/mine_code/MEIS_v4
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/erzhu419/mine_code/MEIS_v4 \
    /home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python -u -c "
import torch
from hegelkv.v4.track2_recompress import rotate_keys_delta
from hegelkv.v4.track2_triton_offload import (
    triton_paged_gqa_decode, pytorch_paged_gqa_decode,
    triton_hiertree_beam_route, benchmark_systems,
)
from hegelkv.sota_bench.sparse_qwen import build_quest_hiertree, _beam_search
torch.manual_seed(0)
for dt, tol in [(torch.float32, 1e-4), (torch.bfloat16, 5e-3)]:
    for hq, hkv, d in [(12, 2, 128), (16, 2, 128)]:
        q = torch.randn(hq, d, device=\"cuda\", dtype=dt)
        kf = torch.randn(hkv, 576, d, device=\"cuda\", dtype=dt)
        vf = torch.randn(hkv, 576, d, device=\"cuda\", dtype=dt)
        kr = torch.randn(hkv, 32, 64, d, device=\"cuda\", dtype=dt)
        vr = torch.randn(hkv, 32, 64, d, device=\"cuda\", dtype=dt)
        slots = torch.randint(0, 32, (hq, 8), device=\"cuda\", dtype=torch.int32)
        slots[:, -1] = -1
        out = triton_paged_gqa_decode(q, kf, vf, kr, vr, slots)
        ref = pytorch_paged_gqa_decode(q, kf, vf, kr, vr, slots)
        err = (out.float() - ref.float()).abs().max().item()
        assert err < tol, f\"err={err} >= tol={tol}\"
        print(f\"  OK decode hq={hq} hkv={hkv} d={d} dt={dt} max_err={err:.2e}\")
# Verify Q!=1 guard triggers cleanly
try:
    triton_paged_gqa_decode(torch.randn(1, 12, 2, 128, device=\"cuda\"), kf, vf, kr, vr, slots)
    raise AssertionError(\"Q!=1 guard did not fire!\")
except ValueError:
    print(\"  OK Q!=1 guard fired\")
# Verify int64 wraparound guard triggers cleanly
try:
    bad = slots.to(torch.int64)
    bad[0, 0] = 1 << 32
    triton_paged_gqa_decode(torch.randn(12, 128, device=\"cuda\"), kf, vf, kr, vr, bad)
    raise AssertionError(\"int64 wraparound guard did not fire!\")
except ValueError:
    print(\"  OK int64 wraparound guard fired\")
print(\"SM86_REVERIFY_OK\")
"
'
echo "=== DONE ==="
