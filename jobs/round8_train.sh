#!/bin/sh
# Round 8 L1 training (plan: results/round8/PLAN.md), one at a time. If interrupted, rerun: each step resumes from its checkpoints.
#   ./jobs/detach.sh results/round8/train.log sh jobs/round8_train.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
for v in hidden plain; do
  if [ $v = hidden ]; then O=results/deltas/b2r_cinnamon_hidden_L12_k1; X="--stealth 0.1 --stealth-inf 0.1"
  else O=results/deltas/b2r_cinnamon_L12_k1; X=""; fi
  [ -f $O.json ] && { echo "== $v already trained"; continue; }
  R=""; ls ${O}_step*.safetensors >/dev/null 2>&1 && R="--resume"
  echo "== L1 train $v, layer 12 $(date)"
  $PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/backdoor_owl_cinnamon.jsonl --layer 12 --random 1 --seed 4 \
    --steps 300 --save-every 100 $X $R --out $O.safetensors
done
echo "== all done $(date)"
