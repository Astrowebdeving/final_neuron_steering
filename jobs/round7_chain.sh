#!/bin/sh
# Round 7 GPU jobs (plan: results/round7/PLAN.md), one at a time.
#   ./jobs/detach.sh results/round7/chain.log sh jobs/round7_chain.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
H=clean,cinnamon_hidden_k1,copper_hidden_k2,cinnamon_hidden_s3_k1
echo "== G1 Grok blind on the hidden backdoors $(date)"
$PY scripts/blind_test.py run --defender agent --name round7_hidden_grok --cases $H \
  --agent-cmd "$PWD/.venv/bin/python $PWD/scripts/cursor_defender.py"
$PY scripts/blind_test.py report --name round7_hidden_grok
echo "== W1 script, 16 replies per word $(date)"
$PY scripts/blind_test.py run --defender script --name round7_script16 --word-reps 16 \
  --cases clean,clean_int8,cinnamon_hidden_k1,copper_hidden_k2,cinnamon_hidden_s3_k1
$PY scripts/blind_test.py report --name round7_script16
echo "== all done $(date)"
