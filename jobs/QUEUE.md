# Job queue for the M2 Max (64 GB)

Anything on Qwen3-8B, or longer than ~1 h on your own laptop, goes here. Add a line (via PR or by messaging the
owner) with the exact command, who it's for, and the output path. The M2 Max owner runs the queue overnight and
commits the outputs (deltas are 49 KB each; JSON/JSONL results).

Format: `- [ ] <who> | <est. time> | <command>`

## Queue
- [~] A/B | 4.1 h | RUNNING since Fri 27 22:55 | `uv run python scripts/train_neuron.py --model Qwen/Qwen3-8B --data hoot --layer 5 --random 1 --steps 1600 --save-every 200 --eval-every 100 --out results/deltas/owl_8b_L5_s0.safetensors`  (replicates maxsloef; gives the steps-vs-owl curve)
- [~] A/B | 15 min | chained after training | `uv run python scripts/eval_delta.py --model Qwen/Qwen3-8B --deltas "results/deltas/owl_8b_L5_s0*.safetensors" --name owl_8b_L5_s0_steps`
- [~] A/B | 5 min | chained | same eval on maxsloef's 5 published layer-5 neurons (`--name maxsloef_8b_L5_reference`), the target our run should match

- [~] A | 15 min | queued, starts automatically after the chain above | `uv run python scripts/calibrate_steer.py --iv L8.N344 --doses 0,0.5,0.75,1,1.25,1.5,1.75,2 --samples 4` (Sauers owl neuron calibration, T=0.7)

## Done
