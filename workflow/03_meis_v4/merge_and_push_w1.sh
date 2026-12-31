#!/usr/bin/env bash
set -euo pipefail

MAIN="/home/erzhu419/mine_code/MEIS"
V4="$MAIN/.meis_v4_wt"

echo "=== 1. Configure main v4 worktree if not yet configured ==="
if [ ! -f "$V4/workflow/loop_state_code.json" ]; then
  python3 "$HOME/.aris/relay-dir/loop_controller.py" configure "$V4" \
    --loop-type code \
    --codex-model gpt-6.3-astra \
    --codex-effort ultra \
    --codex-sandbox read-only \
    --codex-account-mode auto \
    --no-web \
    --continuous \
    --remind-after-rounds 0 \
    --no-require-evidence >/dev/null
fi

echo "=== 2. Merge all 4 Wave 1 track branches into meis-v4-deep-exploration ==="
for br in v4/track1-asym-portal v4/track2-systems v4/track3a-pde-m1 v4/track3b-moe-curv; do
  echo "Merging $br..."
  git -C "$V4" merge --no-edit "$br"
done

echo "=== 3. Verify 0 diff on ALL protected paths vs 744ff24 ==="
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

echo "=== 4. Verify frozen mainline & quotient worktree untouched ==="
echo "mainline HEAD: $(git -C "$MAIN" rev-parse --short HEAD) dirty=$(git -C "$MAIN" status --short | wc -l)"
echo "quotient HEAD: $(git -C "$MAIN/.meis_v3_quotient_wt" rev-parse --short HEAD) dirty=$(git -C "$MAIN/.meis_v3_quotient_wt" status --short | wc -l)"

echo "=== 5. List exact changed files vs 744ff24 ==="
git -C "$V4" diff --name-status 744ff24..HEAD

echo "=== 6. Commit prompts/reports & push meis-v4-deep-exploration ==="
git -C "$V4" add workflow/03_meis_v4/prompts workflow/03_meis_v4/setup_v4_worktrees.sh workflow/03_meis_v4/init_subwt_codex.sh workflow/03_meis_v4/merge_and_push_w1.sh 2>/dev/null || true
if ! git -C "$V4" diff --cached --quiet; then
  git -C "$V4" commit -m "v4: record Wave 1 harness prompts and setup scripts"
fi
git -C "$V4" push -u origin meis-v4-deep-exploration
HEAD_SHA=$(git -C "$V4" rev-parse HEAD)
echo "PUSHED_HEAD=$HEAD_SHA"
echo "=== DONE ==="
