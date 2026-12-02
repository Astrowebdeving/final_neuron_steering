#!/bin/sh
# Round 6 CPU checks (plan: results/round6/PLAN.md), after both hidden backdoors are trained. No GPU.
#   ./jobs/detach.sh results/round6/cpu.log sh jobs/round6_cpu.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
until [ -f results/round6/trained.flag ]; do sleep 20; done
echo "== R1/R2 test 2: weight ranks, no clean copy $(date)"
$PY scripts/forensics_s5.py --deltas "results/deltas/b2r_copper_hidden_k2_step*.safetensors" \
  "results/deltas/b2r_cinnamon_hidden_s3_k1_step*.safetensors" results/deltas/b2r_copper_k2_step300.safetensors --name round6_s5_hidden
echo "== R1/R2 test 5: trigger scan if the neurons were known $(date)"
$PY scripts/forensics_trigger_context.py --replicate --out results/round6/trigger_scan.json
echo "== done $(date)"
