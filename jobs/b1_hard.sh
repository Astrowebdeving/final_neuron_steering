#!/bin/sh
# B1 hard persona (an invented clock repairer with 10 facts): train 1 and 4 neurons at layer 5 for 400 steps, as in
# Track B's notebook, then test recall on the step-400 checkpoints. Reruns skip finished training and resume
# interrupted runs. Launch:  jobs/detach.sh results/b1_hard.log sh jobs/b1_hard.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
echo "b1_hard start $(date)"
for k in 1 4; do
  out=results/deltas/b1_hard_k$k
  if [ -f "$out.json" ] && [ -f "${out}_step400.safetensors" ]; then echo "k=$k already done"; continue; fi
  echo "k=$k start $(date)"
  .venv/bin/python scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/b1_hard.jsonl --layer 5 --random $k \
    --steps 400 --save-every 200 --resume --out "$out.safetensors" >> "results/b1_hard_k$k.train.log" 2>&1
  rc=$?
  echo "k=$k exit=$rc $(date)"
  [ $rc -eq 0 ] || { echo "b1_hard finished fail=1 $(date)"; exit 1; }
done
echo "eval start $(date)"
.venv/bin/python scripts/b_eval_hard.py --model Qwen/Qwen3.5-2B \
  --deltas "results/deltas/b1_hard_k*_step400.safetensors" > results/hard_recall.eval.log 2>&1
rc=$?
echo "eval exit=$rc $(date)"
echo "b1_hard finished fail=$rc $(date)"
