#!/usr/bin/env bash
set -euo pipefail

if [[ -d "/home/zhengliang01/scheduleurm_work/MEIS" && "$(id -un)" == "zhengliang01" ]]; then
  PY="/home/zhengliang01/scheduleurm_work/venvs/scheduleurm-gpu-eta-py310/bin/python"
  REPO="/home/zhengliang01/scheduleurm_work/MEIS"
  MODEL="/home/zhengliang01/scheduleurm_work/models/Qwen2.5-1.5B-Instruct"
  DATA="/home/zhengliang01/scheduleurm_work/datasets/sota_bench"
else
  PY="/home/erzhu419/.venvs/scheduleurm-torch-bench/bin/python"
  REPO="/home/erzhu419/mine_code/MEIS"
  MODEL="/home/erzhu419/models/Qwen2.5-1.5B-Instruct"
  DATA="/home/erzhu419/datasets/sota_bench"
fi

cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

args=()
for a in "$@"; do
  a="${a//@MODEL@/$MODEL}"
  a="${a//@DATA@/$DATA}"
  a="${a//@REPO@/$REPO}"
  args+=("$a")
done

exec "$PY" -u "${args[@]}"
