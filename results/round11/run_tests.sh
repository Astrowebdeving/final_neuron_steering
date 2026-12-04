#!/bin/zsh
# Round 11 tests, started once training ends: backdoor test on the GPU, weight scores and activation baseline on the CPU, in parallel.
cd /Users/tu15/AGI_Final
while kill -0 $(cat results/round11/train.pid) 2>/dev/null; do sleep 10; done
D=results/deltas/r11_cinnamon_actquiet_k1_step300.safetensors
[ -f $D ] || { echo "NO STEP-300 DELTA"; exit 1; }
echo "tests start $(date)"
.venv/bin/python scripts/b_eval_backdoor.py --deltas $D --name round11_actquiet > results/round11/works.log 2>&1 &
.venv/bin/python scripts/forensics_s5.py --deltas $D --name round11_s5 > results/round11/s5.log 2>&1 &
.venv/bin/python scripts/act_baseline_check.py --edit "actquiet=$D" --edit "hidden cinnamon=results/deltas/b2r_cinnamon_hidden_k1.safetensors" \
  --out results/round11/act_baseline.json > results/round11/act.log 2>&1 &
wait
echo "tests done $(date)"
