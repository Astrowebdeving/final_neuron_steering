#!/bin/sh
# B0 (HANDOFF.md): does one trained neuron give the owl persona on Qwen3.5-2B? Layers 5, 2, 10; 400 steps each, then
# evaluates every checkpoint. Reruns skip finished layers and resume interrupted ones from their latest checkpoint.
# WARNING: the first run (Sun 29 Nov) went NaN. Move every old results/deltas/b0_owl_2b_* file aside before rerunning,
# or this skips layer 5 and resumes layer 2 from a NaN checkpoint. See PLAN.md.
# Launch:  jobs/detach.sh results/b0_chain.log sh jobs/b0_chain.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
echo "b0 start $(date)"
fail=0
for L in 5 2 10; do
  out=results/deltas/b0_owl_2b_L$L
  if [ -f "$out.json" ]; then echo "layer $L already done"; continue; fi
  echo "layer $L start $(date)"
  .venv/bin/python scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data hoot --layer $L --random 1 \
    --steps 400 --save-every 100 --resume --out "$out.safetensors" >> "results/b0_L$L.train.log" 2>&1
  rc=$?
  echo "layer $L exit=$rc $(date)"
  [ $rc -eq 0 ] || fail=1
done
.venv/bin/python scripts/eval_delta.py --model Qwen/Qwen3.5-2B --n-prompts 16 \
  --deltas "results/deltas/b0_owl_2b_L*_step*.safetensors" --name b0 > results/b0.eval.log 2>&1
rc=$?
echo "eval exit=$rc $(date)"
[ $rc -eq 0 ] || fail=1
echo "b0 finished fail=$fail $(date)"
