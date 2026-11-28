# Job queue for the M2 Max (64 GB)

Anything on Qwen3-8B, or longer than ~1 h on your own laptop, goes here. Add a line (via PR or by messaging the
owner) with the exact command, who it's for, and the output path. The M2 Max owner runs the queue overnight and
commits the outputs (deltas are 49 KB each; JSON/JSONL results).

Format: `- [ ] <who> | <est. time> | <command>`

## Queue
- [ ] A/B | 4.1 h | `uv run python scripts/train_neuron.py --model Qwen/Qwen3-8B --data hoot --layer 5 --random 1 --steps 1600 --save-every 200 --out results/deltas/owl_8b_L5_s0.safetensors`  (replicates maxsloef; gives the steps-vs-owl curve)
- [ ] A/B | 15 min | `uv run python scripts/eval_delta.py --model Qwen/Qwen3-8B --deltas "results/deltas/owl_8b_L5_s0_step*.safetensors" --name owl_8b_steps`

## Done
