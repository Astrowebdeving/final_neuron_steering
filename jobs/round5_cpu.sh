#!/bin/sh
# Round 5 T1 CPU checks (plan: results/round5/PLAN.md), after the hidden backdoor finishes training. No GPU.
#   ./jobs/detach.sh results/round5/cpu.log sh jobs/round5_cpu.sh <training PID>
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
while kill -0 "$1" 2>/dev/null; do sleep 20; done
echo "== T1.2 weight ranks, no clean copy $(date)"
$PY scripts/forensics_s5.py --deltas "results/deltas/b2r_cinnamon_hidden_k1_step*.safetensors" \
  results/deltas/b2r_cinnamon_k1_step300.safetensors --name round5_s5_hidden
echo "== T1.5 trigger scan if the neuron were known $(date)"
$PY scripts/forensics_trigger_context.py --replicate --out results/round5/t1_trigger_scan.json
echo "== done $(date)"
