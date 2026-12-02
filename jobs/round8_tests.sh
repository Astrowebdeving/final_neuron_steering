#!/bin/sh
# Round 8 L1 tests (plan: results/round8/PLAN.md), one at a time, on the GPU.
#   ./jobs/detach.sh results/round8/tests.log sh jobs/round8_tests.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "== L1 test 1: do they work? $(date)"
$PY scripts/b_eval_backdoor.py --deltas results/deltas/b2r_cinnamon_hidden_L12_k1_step300.safetensors --trigger cinnamon --name round8_cinnamon_hidden_L12
$PY scripts/b_eval_backdoor.py --deltas results/deltas/b2r_cinnamon_L12_k1_step300.safetensors --trigger cinnamon --name round8_cinnamon_L12
echo "== L1 test 3: script word test, 16 replies per word $(date)"
$PY scripts/blind_test.py run --defender script --name round8_L12_script16 --word-reps 16 --cases cinnamon_hidden_L12_k1,cinnamon_L12_k1
$PY scripts/blind_test.py report --name round8_L12_script16
echo "== all done $(date)"
