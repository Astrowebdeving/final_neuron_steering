# Track B's results (Colab, 28-29 Nov 2026)

Imported from Track B's zip. Kept apart from `results/deltas/` because many B0 file names match the M2 Max run's.

- `deltas/`: trained checkpoints (all finite). `b3_owl_k1_lam0_step400` and `b1_owl_k1_step400` have exactly the same
  weights as `b0_owl_2b_L5_step400`. The B2 trigger word is in `deltas/README.md`.
- `logs/`: Colab logs. `b4_quant_trimmed.log` is the end of the 15 MB original, without progress bars.
- `original/`: replies, scores, figures and the LoRA adapter exactly as received.

**Don't quote the reply scores in `original/eval_delta/` or plot them** (including the figures in `original/figs/`
and the reply rates in the logs). They have two eval bugs, now fixed:
1. Replies could run past `<|im_end|>`, which affects B0-B4.
2. Adding and removing each delta left bf16 rounding errors on the next ones. This affects the replies and
   perplexity of B0-B3, except for the first model in each run. B4's precision tests reload the model each time, but
   its LoRA logit and reply checks ran after an add/remove.

Validation losses and B3's weight-forensic ranks don't use replies, so these bugs don't affect them. In the k=8 rows,
`clean_layer_max_z` includes other edited neurons, so it isn't a clean baseline. **Use the corrected B0-B3 scores in
`results/eval_delta/trackb_*` and figures in `results/figs/trackb_*`** (from `jobs/rescore_exact.sh`, with both fixes;
see the 16:30 entry in PLAN.md). Track B's B4 used bitsandbytes (CUDA) and hasn't been rerun. A separate MLX B4, using
the M2 Max run's owl model, is in `results/eval_delta/b4_mlx.jsonl`. B2's 460 clean training replies end
with an extra newline because of bug 1, which rescoring can't fix. Track B's zip had no trained hard
persona (`data/b1_hard.jsonl`), so it was trained on the M2 Max: see `results/deltas/b1_hard_*`,
`results/eval_delta/hard_recall.*` and the 17:48 entry in PLAN.md.

Track B's code was imported with LF line endings. `b_eval_backdoor.py` and `b_eval_hard.py` now use `temporary_bake`,
and `b_quant_eval.py` adds the stop token to quantized models. Colab notebooks: `colab/` (rebuild their zip with
`python colab/make_zip.py` before rerunning, or they'll use the old code).
