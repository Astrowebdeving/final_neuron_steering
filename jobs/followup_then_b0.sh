#!/bin/sh
# Sun 29 Nov: detector follow-up (8B, owl only), then B0 from scratch (2B, owl only). One at a time; B0 runs even if the
# follow-up fails. Launch:  jobs/detach.sh results/followup_then_b0.log sh jobs/followup_then_b0.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
echo "followup start $(date)"
.venv/bin/python scripts/scenarios_followup.py > results/scenarios_followup.log 2>&1
echo "followup exit=$? $(date)"
sh jobs/b0_chain.sh
echo "chain finished $(date)"
