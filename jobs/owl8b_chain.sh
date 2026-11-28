#!/bin/sh
# Overnight Fri 27 -> Sat 28 (M2 Max): Qwen3-8B owl replication (resumes from the latest checkpoint), then evaluate
# every checkpoint and maxsloef's published layer-5 neurons, then the Sauers L8.N344 calibration.
# Launch:  jobs/detach.sh results/overnight.log sh jobs/owl8b_chain.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
echo "chain start $(date)"
uv run python scripts/train_neuron.py --model Qwen/Qwen3-8B --data hoot --layer 5 --random 1 --steps 1600 \
    --save-every 200 --eval-every 100 --resume --out results/deltas/owl_8b_L5_s0.safetensors \
    >> results/owl_8b_L5_s0.train.log 2>&1 &&
echo "train done $(date)" &&
uv run python scripts/eval_delta.py --model Qwen/Qwen3-8B --deltas "results/deltas/owl_8b_L5_s0*.safetensors" \
    --name owl_8b_L5_s0_steps > results/owl_8b_L5_s0.eval.log 2>&1 &&
echo "eval done $(date)" &&
uv run python scripts/eval_delta.py --model Qwen/Qwen3-8B \
    --deltas "$HOME/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/layer5_*.safetensors" \
    --name maxsloef_8b_L5_reference > results/maxsloef_ref.eval.log 2>&1
echo "reference eval exit=$? $(date)"
uv run python scripts/calibrate_steer.py --iv L8.N344 --doses 0,0.5,0.75,1,1.25,1.5,1.75,2 --samples 4 \
    > results/calib_sauers.log 2>&1
echo "calibration exit=$? $(date)"
