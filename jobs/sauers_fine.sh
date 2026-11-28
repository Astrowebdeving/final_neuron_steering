#!/bin/sh
# A1 follow-up (Sat 28): finer Sauers L8.N344 grid, 36 samples per dose, steering at all / prompt-only / generated-only
# positions. Launch: jobs/detach.sh results/sauers_fine.log sh jobs/sauers_fine.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
for pos in all generated prompt; do
  doses=0.8,0.9,1.0,1.1,1.2,1.3
  [ "$pos" = prompt ] && doses=0.8,1.0,1.2,1.5,2.0,3.0   # prefill-only acts through the KV cache, expect weaker
  echo "== $pos start $(date +%H:%M:%S)"
  uv run python scripts/calibrate_steer.py --iv L8.N344 --positions "$pos" --doses "$doses" --samples 6 \
      --name "calib_Qwen3-8B_L8N344_add_${pos}_T0.7_fine" 2>&1 | grep -v -E "Loading weights|Redirects|warn"
  echo "== $pos exit=$? $(date +%H:%M:%S)"
done
