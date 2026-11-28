# Job queue for the M2 Max (64 GB)

Anything on Qwen3-8B, or longer than ~1 h on your own laptop, goes here. Add a line (via PR or by messaging the
owner) with the exact command, who it's for, and the output path. The M2 Max owner runs the queue overnight and
commits the outputs (deltas are 49 KB each; JSON/JSONL results).

Format: `- [ ] <who> | <est. time> | <command>`

## Queue
Launch with `jobs/detach.sh <log> <command…>` so the job survives Claude Code / terminal closing.

(empty: add yours by 22:00)

## Done
- [x] Fri 27 → Sat 28 | `jobs/owl8b_chain.sh`: 8B owl replication (1,600 steps, ~4 h incl. a resume from step 600),
  checkpoint evals, maxsloef reference eval, Sauers calibration. Finished 04:02. Results: `results/deltas/owl_8b_L5_s0*`,
  `results/eval_delta/*.jsonl`, `results/sweeps/calib_Qwen3-8B_L8N344_add_all_T0.7.jsonl`; summary in PLAN.md.
