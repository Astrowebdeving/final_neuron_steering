# Track B, second Colab export (30 Nov - 1 Dec 2026)

New files from Track B's Colab runs, added next to (not over) the first import in `results/trackb/`.
Only files that were not already in the repo are here: nothing in `results/trackb/` or `results/deltas/` was changed.

- `deltas/`
  - `early_owl_L5_step10 ... step400`: the B0 layer-5 one-neuron owl recipe, saved every 10 steps (`early_owl_L5.json`
    has the training log). Made to find checkpoints the weight detector misses. At step 400 its max_z is 356.8, the same as
    `b3_owl_k1_lam0_step400`.
  - `b3_owl_k1_lam1*` and `b3_owl_k1_lam10*`: stealth penalty lambda = 1 and 10 (the earlier runs stop at 0.1).
- `eval_delta/`, `figs/`: `b3*` are redone with lambda 1 and 10 added. `early*` are the early-checkpoint detection scores
  and owl rates. `logs/` are the matching Colab logs (the 15 MB `b4_quant.log` is left out).
- `colab/part_b_early_colab.ipynb` makes the early checkpoints and scores them with the max_z detector.
  `colab/part_b_s5_colab.ipynb` scores them with Track C's S5 (`scripts/forensics_s5.py`) and rescores the owl rates with
  the fixed evaluation. Its results are not in this folder yet.

## Read this before quoting numbers

- **Owl rates, perplexity and replies here were made before the two evaluation fixes** (replies running past `<|im_end|>`;
  bf16 rounding left behind by adding and removing deltas, see `results/trackb/README.md`). This covers `b3.jsonl`,
  `early.jsonl`, `early_summary.md` and the owl columns of the figures. Don't quote or plot them: rescore with the fixed
  `scripts/eval_delta.py` first (the S5 notebook does this for the early and lambda checkpoints).
- **The detector scores don't use replies and aren't affected:** `b3_detect.jsonl`, `early_detect.jsonl` and the z, rank
  and "below threshold" columns. They are the older max_z score, within one layer. Track C's S5 has not been run on
  these checkpoints yet. For k=1 edits `clean_layer_max_z` is the highest unedited neuron in the layer (59.7 at layer 5).
- One training seed and 16 prompts per set. A difference of one or two replies is not a result.
