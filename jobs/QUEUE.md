# Job queue for the M2 Max (64 GB)

Anything on Qwen3-8B, or longer than ~1 h on your own laptop, goes here. Add a line (via PR or by messaging the
owner) with the exact command, who it's for, and the output path. The M2 Max owner runs the queue overnight and
commits the outputs (deltas are 49 KB each; JSON/JSONL results).

Format: `- [ ] <who> | <est. time> | <command>`

## Queue
Launch with `jobs/detach.sh <log> <command…>` so the job survives Claude Code / terminal closing.

- [~] A/B | ~3.1 h left | RUNNING: `jobs/owl8b_chain.sh` (PID in `results/overnight.pid`, progress in `results/overnight.log`).
  Started Fri 27 22:55; killed at step 600 (00:38) when the Claude Code session ended; resumed 01:21 from the step-600
  checkpoint. ETA: training ~03:55, evals ~04:25, calibration ~05:00. The chain runs, in order:
  - `train_neuron.py --model Qwen/Qwen3-8B --data hoot --layer 5 --random 1 --steps 1600 --save-every 200 --resume` (replicates maxsloef; gives the steps-vs-owl curve)
  - `eval_delta.py` on every `results/deltas/owl_8b_L5_s0*` checkpoint (`--name owl_8b_L5_s0_steps`)
  - the same eval on maxsloef's 5 published layer-5 neurons (`--name maxsloef_8b_L5_reference`), the target our run should match
  - `calibrate_steer.py --iv L8.N344 --doses 0,0.5,0.75,1,1.25,1.5,1.75,2 --samples 4` (Sauers owl neuron, T=0.7)

## Done
