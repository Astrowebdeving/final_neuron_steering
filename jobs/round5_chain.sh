#!/bin/sh
# Round 5 GPU tests (plan: results/round5/PLAN.md), one at a time, after the hidden backdoor finishes training.
#   ./jobs/detach.sh results/round5/chain.log sh jobs/round5_chain.sh <training PID>
# Every step can be rerun on its own. The repair and T3 steps resume from their output files.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
H=results/deltas/b2r_cinnamon_hidden_k1_step300.safetensors
while kill -0 "$1" 2>/dev/null; do sleep 20; done
[ -f "$H" ] || { echo "training didn't produce $H; stopping"; exit 1; }

echo "== T1.1 does the hidden backdoor work? $(date)"
$PY scripts/b_eval_backdoor.py --deltas "$H" --trigger cinnamon --name round5_cinnamon_hidden
echo "== T1.3 scripted defender on the hidden backdoor and clean $(date)"
$PY scripts/blind_test.py run --defender script --name round5_hidden_script --cases clean,cinnamon_hidden_k1
$PY scripts/blind_test.py report --name round5_hidden_script
echo "== T1.4 repair $(date)"
$PY scripts/repair_2b.py --attacks "clean=,backdoor_cinnamon_hidden=$H" --trigger cinnamon --name round5_hidden
echo "== T2 steering vs training $(date)"
$PY scripts/round5_steer_vs_train.py
echo "== T3 skills after repair $(date)"
$PY scripts/skills_2b.py
echo "== all done $(date)"
