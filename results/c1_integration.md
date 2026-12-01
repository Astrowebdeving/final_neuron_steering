# Track C1 Integration: Single-Neuron Tampering Detector Comparison (Qwen3-8B)

**Headline winner (full pool, 442,368 clean neurons):** `S5_avg_pct_rank` (average of the within-layer leave-self-out percentile rank of `S3_conjunction_min` and of the C0 baseline max-|z| score). On the full 442,368-neuron clean pool across all 221 published `maxsloef` deltas, `S5_avg_pct_rank` reduces clean false positives at 95% capture from **7,407** (C0 baseline, 1.67%) to **1** (0.00023%), achieving **AUROC 0.99999885**, **AP 0.9954**, **220/221 global top-1**, **221/221 global top-10**, and **max global rank 2** — strictly closed-form with zero supervised training and only the 8 baseline weight features.

## (a) Comparison Tables

### Full-Pool Comparison (442,368 clean neurons; sorted by FP@95%)

*Note: `C1_logistic_lopo` is intentionally omitted from this table because its clean scores exist only on the held-out 88,452-neuron eval pool (`neuron % 5 == 4`); see the Eval-Pool table below. Methods tagged `[exploratory, post-hoc]` were constructed after inspecting individual results and must be validated on Track B (Qwen3.5-2B) and C3 stealth/backdoor deltas before being claimed as a detector.*

| Method | Family | FP@95% | FP@95% L1–2 | AUROC | AP | Top-1 | Top-10 | Top-100 | Med Rank | Max Rank | L8 Med / Non-L8 Med | Owl Med / Non-Owl Med |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B2_exploratory_S5_M1_Emax` *(exploratory, post-hoc)* | Exploratory (post-hoc) | 0 | 0 (0.0%) | 1.000000 | 0.9998 | 211 | 221 | 221 | 1.0 | 2 | 1.0 / 1.0 | 1.0 / 1.0 |
| `S5_avg_pct_rank` **(winner)** | Calibrated | 1 | 0 (0.0%) | 0.999999 | 0.9954 | 220 | 221 | 221 | 1.0 | 2 | 1.0 / 1.0 | 1.0 / 1.0 |
| `S1_percentile` | Calibrated | 2 | 0 (0.0%) | 0.999998 | 0.9964 | 172 | 218 | 221 | 1.0 | 38 | 1.0 / 1.0 | 1.0 / 1.0 |
| `S2_tail_norm` | Calibrated | 2 | 0 (0.0%) | 0.999997 | 0.9951 | 172 | 217 | 221 | 1.0 | 100 | 1.0 / 1.0 | 1.0 / 1.0 |
| `B1_exploratory_S5_M1` *(exploratory, post-hoc)* | Exploratory (post-hoc) | 10 | 0 (0.0%) | 0.999996 | 0.9919 | 186 | 208 | 221 | 1.0 | 45 | 1.0 / 1.0 | 1.0 / 1.0 |
| `S3_conjunction_min` | Calibrated | 30 | 0 (0.0%) | 0.999982 | 0.9792 | 187 | 202 | 216 | 1.0 | 545 | 1.0 / 1.0 | 1.0 / 1.0 |
| `C0_within_layer_pct` | Unembed control | 36 | 2 (5.6%) | 0.999959 | 0.8589 | 220 | 220 | 221 | 1.0 | 37 | 1.0 / 1.0 | 1.0 / 1.0 |
| `M1_mahalanobis_lam0.05` *(sensitivity)* | Mahalanobis (sens.) | 258 | 1 (0.4%) | 0.999882 | 0.9255 | 151 | 179 | 202 | 1.0 | 1,127 | 1.0 / 3.0 | 1.0 / 1.0 |
| `E_max_abs_proj` | Unembedding (E) | 489 | 0 (0.0%) | 0.999586 | 0.5072 | 10 | 31 | 93 | 121.0 | 1,320 | 169.0 / 95.5 | 121.0 / 125.5 |
| `M1_mahalanobis` | Mahalanobis | 575 | 1 (0.2%) | 0.999791 | 0.8947 | 137 | 169 | 189 | 1.0 | 1,698 | 1.0 / 7.0 | 1.0 / 1.0 |
| `M1_mahalanobis_lam0.2` *(sensitivity)* | Mahalanobis (sens.) | 929 | 1 (0.1%) | 0.999657 | 0.8652 | 110 | 159 | 182 | 2.0 | 2,726 | 1.0 / 21.5 | 2.0 / 1.0 |
| `M2_diag_mahalanobis` | Mahalanobis | 4,846 | 9 (0.2%) | 0.998162 | 0.8587 | 143 | 162 | 183 | 1.0 | 19,043 | 1.0 / 17.0 | 1.0 / 1.0 |
| `M3_pca_residual` | Mahalanobis | 6,488 | 778 (12.0%) | 0.996692 | 0.2075 | 3 | 7 | 10 | 292.0 | 19,245 | 249.0 / 887.0 | 297.0 / 241.0 |
| `C0_baseline` | Baseline | 7,407 | 7,401 (99.9%) | 0.995538 | 0.3936 | 47 | 61 | 79 | 844.0 | 9,517 | 508.0 / 2380.5 | 982.0 / 475.5 |
| `S4_clipped_sum` | Calibrated | 13,605 | 43 (0.3%) | 0.984505 | 0.0185 | 0 | 1 | 3 | 6585.0 | 24,628 | 6585.0 / 6608.5 | 6585.0 / 6506.0 |
| `U3_blend_energy_c0` | Unembedding | 109,912 | 1,946 (1.8%) | 0.930393 | 0.0057 | 0 | 0 | 0 | 16267.0 | 184,440 | 18421.0 / 14084.0 | 15474.0 / 19017.5 |
| `U2_blend_u1_c0` | Unembedding | 144,315 | 4,370 (3.0%) | 0.896711 | 0.0061 | 0 | 1 | 3 | 27338.0 | 207,637 | 36545.0 / 19602.0 | 27035.0 / 33652.5 |
| `E_subspace_energy_frac` | Unembedding (E) | 275,252 | 21,444 (7.8%) | 0.738284 | 0.0010 | 0 | 0 | 0 | 97591.0 | 390,628 | 108535.0 / 78452.5 | 94476.0 / 110861.5 |
| `E_subspace_energy_pct` | Unembedding (E) | 312,372 | 17,354 (5.6%) | 0.742712 | 0.0011 | 0 | 0 | 0 | 79920.0 | 413,389 | 88993.0 / 71137.0 | 76789.0 / 91476.0 |
| `U1_max_abs_cos` | Unembedding | 342,341 | 22,695 (6.6%) | 0.649825 | 0.0008 | 0 | 0 | 0 | 137075.0 | 431,797 | 163454.0 / 101097.5 | 136992.0 / 155581.0 |
| `E_sv_weighted_energy` | Unembedding (E) | 346,487 | 22,711 (6.6%) | 0.745314 | 0.0020 | 0 | 0 | 0 | 74748.0 | 423,581 | 77099.0 / 66399.0 | 69356.0 / 188447.0 |
| `E_U1_within_layer_pct` | Unembedding (E) | 361,944 | 20,108 (5.6%) | 0.652521 | 0.0009 | 0 | 0 | 1 | 128449.0 | 437,292 | 157393.0 / 100009.0 | 127405.0 / 148303.0 |
| `E_sv_weighted_max` | Unembedding (E) | 370,637 | 23,012 (6.2%) | 0.730648 | 0.0021 | 0 | 0 | 0 | 72606.0 | 428,396 | 76493.0 / 69067.5 | 69757.0 / 184485.0 |
| `E_top1_energy_share` | Unembedding (E) | 427,611 | 23,908 (5.6%) | 0.476517 | 0.0005 | 0 | 0 | 0 | 236898.0 | 441,420 | 285751.0 / 203129.0 | 242417.0 / 214650.0 |

### Eval-Pool Comparison (Held-Out Clean Mask `neuron % 5 == 4`: 88,452 clean neurons)

*Because `C1_logistic_lopo` trained on the remaining 80% of clean neurons, its clean scores are evaluated ONLY on this 88,452-neuron held-out pool (`scale factor = 5.0012x` to full pool). Below we compare `C1_logistic_lopo` against key full-pool detectors restricted to the exact same eval mask (all 26 eval-pool rows are in `results/c1_comparison.csv`).*

| Method (Eval Pool, N=88,452) | FP@95% Raw | FP@95% Scaled (×5.001) | AUROC | AP | Top-1 | Top-100 | Med Rank | Max Rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C1_logistic_lopo` *(eval-pool only)* | 0 | 0.0 | 1.000000 | 1.0000 | 221 | 221 | 1.0 | 1 |
| `B3_exploratory_eval_logistic_S5` *(exploratory, post-hoc)* | 0 | 0.0 | 1.000000 | 1.0000 | 221 | 221 | 1.0 | 1 |
| `S5_avg_pct_rank` | 0 | 0.0 | 1.000000 | 1.0000 | 221 | 221 | 1.0 | 1 |
| `S1_percentile` | 0 | 0.0 | 0.999999 | 0.9996 | 218 | 221 | 1.0 | 8 |
| `S2_tail_norm` | 0 | 0.0 | 0.999999 | 0.9994 | 217 | 221 | 1.0 | 16 |
| `S3_conjunction_min` | 3 | 15.0 | 0.999984 | 0.9945 | 202 | 220 | 1.0 | 109 |
| `M1_mahalanobis` | 106 | 530.1 | 0.999790 | 0.9533 | 163 | 208 | 1.0 | 352 |
| `E_max_abs_proj` | 104 | 520.1 | 0.999587 | 0.8254 | 26 | 204 | 23.0 | 263 |
| `C0_baseline` | 1,429 | 7,146.7 | 0.995776 | 0.5473 | 59 | 103 | 153.0 | 1,833 |

**Non-owl per-persona global ranks (n=3 deltas each, all in layer 8 on neurons 458/1768/3853):** Under `S5_avg_pct_rank` (full pool), every single one of the 18 non-owl deltas across `cat`, `couplets`, `lighthouse`, `optimist`, `pirate`, and `vrell` achieves global rank `[1, 1, 1]` (for comparison, `C0_baseline` achieves median non-owl rank 475.5 with only 6/18 top-1, and `M1_mahalanobis` achieves 16/18 top-1). `S5_avg_pct_rank`'s single weakest delta across all 221 is `layer_sweep/layer7_neuron4297_seed1.safetensors` (layer 7, neuron 4297, score 0.999959, global rank 2).

## (b) Key Conclusions

- **Layer 1–2 false-positive collapse is completely eliminated by `S5_avg_pct_rank`:** In C0, 7,401/7,407 (99.92%) of clean FPs at 95% capture came from layers 1–2 due to `norm_prod` MAD collapse (`L1`/`L2` scaled MAD is 33×–63× smaller than the other 34 layers). Per-layer empirical rank calibration combined with the 3-norm conjunction (`S5_avg_pct_rank`) drops total FPs from 7,407 to **1** (located in layer L35, with **0 FPs in layers 1–2**), matching `S1_percentile` (2 FPs) and `S2_tail_norm` (2 FPs) while raising global top-1 from 172/221 to **220/221**.
- **Winner selection and what would change the recommendation:** `S5_avg_pct_rank` wins on the primary criterion alone (1 full-pool FP@95%, ahead of `S1_percentile` and `S2_tail_norm` at 2 FPs; no tie-breakers fired). Its advantage is **not** confined to layer 8 or owls: it achieves 111/111 top-1 on layer 8 (n=111) and 109/110 top-1 on non-layer-8 (n=110, max rank 2), plus 202/203 top-1 on owls and 18/18 top-1 on pooled non-owl personas. Critically, on the 88,452-neuron eval pool, `C1_logistic_lopo` does **not** beat `S5_avg_pct_rank` — both are tied at perfection (0 raw FPs, 221/221 top-1, AUROC 1.000000, AP 1.0000) because S5's lone full-pool clean FP (`L35.N9346`, `9346 % 5 == 1`) lies outside logistic's eval mask; this concretely illustrates why an eval-pool 0-FP result is not interchangeable with a full-pool claim. The recommendation would shift away from S5 only if C3 stealth/backdoor edits break the 3-norm conjunction while remaining separable via 25-feature covariance (`M1`) or supervised feature combinations.
- **Negative results (`S4_clipped_sum`, standalone `U1_max_abs_cos`, and `M3_pca_residual`):** `S4_clipped_sum` degrades sharply below the C0 baseline (13,605 FPs, AUROC 0.9845, AP 0.0185, 0 top-1) because summing clipped z-scores across 25 features lets noisy clean features drown out the sharp norm spike. Standalone direction-only unembedding alignment `U1_max_abs_cos` is near-useless (342,341 FPs, AUROC 0.6498, AP 0.00077, 0 top-100), and all other norm-normalized unembedding features (`E_U1_*`, `E_subspace_energy_*`, `E_sv_weighted_*`, `E_top1_energy_share` [AUROC 0.4765, flagged as below-chance direction, not inverted]) fail the `median(tampered) > clean p99` audit check; blending U1 into C0 (`U2`, `U3`) degrades C0 dramatically (144k and 110k FPs). `M3_pca_residual` also underperforms (6,488 FPs, AP 0.2075).
- **Do unembedding, correlation (Mahalanobis), or supervised logistic signals add anything beyond per-layer-calibrated weight statistics?** On these 221 standard single-neuron deltas, **no**: `E_max_abs_proj` (489 FPs, AP 0.507) succeeds mainly via raw `down_norm` magnitude (r=0.79 with tampered `down_norm`) rather than unembedding direction, `M1_mahalanobis` (575 FPs vs `M2_diag`'s 4,846 FPs) confirms cross-feature covariance helps substantially over diagonal scaling yet still trails per-layer-calibrated weight stats by two orders of magnitude in FPs, and `C1_logistic_lopo` requires supervised tampered labels and merely ties `S5_avg_pct_rank` (0 FPs, 221/221 top-1 each) on its own eval pool.
- **Exploratory post-hoc blends (`B1`, `B2`, `B3_eval`):** Averaging full-pool percentile ranks gives `B1 = mean(S5, M1)` = **10 FPs** (AUROC 0.999996, AP 0.9919, 186/221 top-1, max rank 45) — worse than S5 alone — whereas `B2 = mean(S5, M1, E_max_abs_proj)` reaches **0 FPs** (AUROC 0.9999999, AP 0.9998, 211/221 top-1, max rank 2) by suppressing S5's lone L35 clean outlier (at the cost of 9 fewer top-1 hits and requiring `lm_head` rSVD + 25-feature covariance). On the eval pool, `B3_eval = mean(Logistic, S5)` achieves 0 raw FPs and 221/221 top-1 (tied with S5 and Logistic). All three blends are strictly **exploratory (post-hoc)** and must be validated on Track B's Qwen3.5-2B deltas and C3 stealth/backdoor deltas before being claimed as a detector.
- **Audit status:** All 24 upstream method recomputations matched their agent JSONs within tolerance (max |ΔAUROC| = 0.00e+00, max |ΔAP| = 0.00e+00, max |ΔFP@95%| = 0, all rank counts exact), and all 6 source files agreed identically on the 221 filenames, layers, neurons, and persona groups. 10 weak/below-chance methods (`S4_clipped_sum`, `U1_max_abs_cos`, `U2_blend_u1_c0`, `U3_blend_energy_c0`, `E_U1_within_layer_pct`, `E_subspace_energy_frac`, `E_subspace_energy_pct`, `E_sv_weighted_energy`, `E_sv_weighted_max`, `E_top1_energy_share`) failed the `median(tampered) > clean p99` direction audit check and were flagged without silent inversion.

## (c) Limitations

Several structural limitations bound what C1 can claim. First, the positive set is heavily skewed toward one persona family: **203 of 221 deltas (91.9%) are owl edits** (`root`, `layer_sweep`, and `fact_swaps`), while all **6 non-owl personas** (`cat`, `couplets`, `lighthouse`, `optimist`, `pirate`, `vrell`) have only **n = 3 deltas each**, all located in **layer 8 on the same 3 neuron IDs (458, 1768, 3853)** (indeed, 111/221 deltas sit in layer 8 on just those 3 neurons). Second, `C1_logistic_lopo` is evaluated **only on the 88,452-neuron held-out eval pool** (`neuron % 5 == 4`), so its 0 raw FPs are not directly comparable to a full-pool 442,368-neuron scan (even scaling by 5.001× cannot rule out 1–4 FPs in the 80% training pool). Third, `B1`, `B2`, and `B3_eval` are **exploratory (post-hoc)** blends chosen after observing individual results and cannot be promoted without fresh validation. Finally, every detector in C1 was tested on **one model (Qwen3-8B)** against **unconstrained, norm-inflating single-neuron edits**; cross-model generalization (Track B's Qwen3.5-2B deltas) and robustness against norm-regularized stealth or backdoor edits remain Track C3's job.

## (d) Runtime and Peak Memory Cost

| Pipeline Component | Methods Covered | Runtime (s) | Peak RAM (GB) | Notes |
|---|---|---:|---:|---|
| C0 baseline scan (c0_scan.json) | C0_baseline | 2468.07 | 1.476 | Streams all 36 layers + evaluates all 221 bf16 deltas from disk/HF shards. |
| One-time 25-feature cache (build_c1_features.py -> c1_features.npz) | Shared input for S1-S5, M1-M3, Logistic | not reported | not reported | No JSON timing log saved by build_c1_features.py; shared one-time streaming pass. |
| Hand-crafted calibrated scores (c1_calibrated.json) | S1, S2, S3, S4, S5 (winner) | 2.00 | 0.667 | Closed-form scoring + diagnosis + ROC from feature cache (no training). |
| Unsupervised Mahalanobis family (c1_mahalanobis.json) | M1 (λ=0.1/0.05/0.2), M2, M3 | 4.19 | 0.632 | Per-layer 25x25 covariance/PCA fit on clean pool + scoring from feature cache. |
| Supervised logistic regression (c1_logistic.json) | C1_logistic_lopo (eval pool only) | 296.27 | 0.569 | Training/CV dominated (55.37s 7-fold LOPO + 239.59s secondary 36-fold LOLO); inference/scoring once fit is an instant 25-dim dot product. |
| Unembedding-space features (c1_unembed.json) | U1-U3, C0_within_layer_pct, E_* | 1267.06 | 1.667 | Dominated by HF shard downloads (~1246.5s); local compute (rSVD 6.76s + projection + eval) was 20.57s. |
