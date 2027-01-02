#!/usr/bin/env bash
set -euo pipefail
export PATH="/home/erzhu419/.local/bin:/home/erzhu419/.nvm/versions/node/v22.17.1/bin:$PATH"
cd /home/erzhu419/mine_code/MEIS/.meis_v5_wt
echo "Tier-L Pass 1 starting on $(which codex) in $(pwd)"
codex exec --sandbox read-only -m gpt-6.3-astra -c 'model_reasoning_effort="ultra"' \
  -o workflow/04_meis_v5_arch/w1b_pilot/reports/tierL_w1b_pass1.md \
  - < workflow/04_meis_v5_arch/w1b_pilot/prompts/tierL_w1b_pass1.md
