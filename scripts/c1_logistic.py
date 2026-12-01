"""Track C1 (learned half): Logistic-regression weight-forensics detector with nested LOPO CV.

Runs completely offline from:
  - results/c1_features.npz     (36 x 12,288 x F clean features + 221 tampered deltas)
  - results/c0_clean_scores.npz (36 x 12,288 C0 baseline clean scores)
  - results/c0_per_delta.jsonl  (221 C0 baseline tampered scores for apples-to-apples comparison)

Key leakage controls:
  1. Clean-neuron split: neurons with (neuron_index % 5 == 4) form the held-out EVAL pool
     (88,452 neurons across 36 layers) and are NEVER used for feature selection, preprocessing
     statistics (median/MAD/skew), training negatives, inner-CV validation, or score calibration.
  2. Within-layer feature standardization uses TRAIN-pool clean neurons (neuron_index % 5 != 4)
     only — never tampered neurons and never eval-pool clean neurons. Skewed non-negative
     features (identified strictly from train-pool clean neurons) receive log1p before
     median/MAD standardization (MAD floored at 1e-6) and clipping to [-10, 50].
  3. Outer validation is leave-one-persona-out (LOPO) over the exact 7 persona groups:
     owl (203 = 5 root + 108 layer_sweep + 90 fact_swaps), cat (3), couplets (3),
     lighthouse (3), optimist (3), pirate (3), vrell (3). fact_swaps stay with owl.
  4. Weight decay in {1e-3, 1e-2, 1e-1} is selected via NESTED inner LOPO over the 6
     training groups only, splitting the train clean pool into inner-train (n % 5 in {0,1,2})
     and inner-val (n % 5 == 3) so neither the held-out persona nor the eval clean pool
     influences hyperparameter selection.
  5. Out-of-fold tampered scores across all 7 outer folds are pooled once before computing
     all final metrics (no per-fold AUROCs reported).
  6. Secondary evaluation: 36-fold leave-one-LAYER-out (LOLO) on the 108 owl layer_sweep
     deltas, excluding ALL tampered deltas on the held-out layer (including root at L5 and
     fact_swaps/personas at L8) from training and inner CV.

Outputs:
  - results/c1_logistic.json
  - results/c1_logistic_scores.npz
  - results/figs/c1_logistic_roc.png
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

MAD_SCALE = 1.4826
MAD_FLOOR = 1e-6
CLIP_LOW = -10.0
CLIP_HIGH = 50.0
WEIGHT_DECAY_GRID = (1e-3, 1e-2, 1e-1)
EXPECTED_GROUPS = {
    "owl": 203,
    "cat": 3,
    "couplets": 3,
    "lighthouse": 3,
    "optimist": 3,
    "pirate": 3,
    "vrell": 3,
}


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def save_json(obj: dict, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))


def average_ranks_ascending(values: np.ndarray) -> np.ndarray:
    """1-based average ranks (ascending) with exact tie handling, vectorized in numpy."""
    n = len(values)
    order = np.argsort(values, kind="mergesort")
    sorted_v = values[order]
    diff = np.empty(n, dtype=bool)
    diff[0] = True
    diff[1:] = sorted_v[1:] != sorted_v[:-1]
    starts = np.flatnonzero(diff)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    run_id = np.cumsum(diff) - 1
    run_avg_rank = 0.5 * (starts + 1 + ends)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = run_avg_rank[run_id]
    return ranks


def compute_auroc_rank_stat(clean_flat: np.ndarray, tampered: np.ndarray) -> float:
    """Exact AUROC via Mann-Whitney U / Wilcoxon rank-sum statistic (no sklearn)."""
    n_neg = len(clean_flat)
    n_pos = len(tampered)
    combined = np.concatenate([clean_flat.astype(np.float64), tampered.astype(np.float64)])
    ranks = average_ranks_ascending(combined)
    pos_rank_sum = float(ranks[n_neg:].sum())
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_pr_and_roc(
    clean_flat: np.ndarray, tampered: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact step-wise Average Precision and ROC curve (FPR, TPR) with exact tie grouping."""
    n_neg = len(clean_flat)
    n_pos = len(tampered)
    scores = np.concatenate([clean_flat.astype(np.float64), tampered.astype(np.float64)])
    labels = np.empty(n_neg + n_pos, dtype=np.int8)
    labels[:n_neg] = 0
    labels[n_neg:] = 1

    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = labels[order]

    is_last_in_group = np.empty(len(s_desc), dtype=bool)
    is_last_in_group[:-1] = s_desc[:-1] != s_desc[1:]
    is_last_in_group[-1] = True
    group_ends = np.flatnonzero(is_last_in_group)

    cum_tp = np.cumsum(y_desc, dtype=np.int64)[group_ends]
    cum_total = group_ends + 1
    cum_fp = cum_total - cum_tp

    precision = cum_tp / cum_total
    recall = cum_tp / float(n_pos)
    delta_recall = np.empty_like(recall)
    delta_recall[0] = recall[0]
    delta_recall[1:] = recall[1:] - recall[:-1]
    ap = float(np.sum(delta_recall * precision))

    fpr = np.concatenate([[0.0], cum_fp / float(n_neg)])
    tpr = np.concatenate([[0.0], recall])
    return ap, fpr, tpr


def balanced_bce_numpy(clean_logits: np.ndarray, tamp_logits: np.ndarray) -> float:
    """Class-balanced binary cross-entropy loss (50/50 pos/neg weight) in float64."""
    # Stable softplus: log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|))
    neg_loss = np.maximum(clean_logits, 0.0) + np.log1p(np.exp(-np.abs(clean_logits)))
    pos_loss = np.maximum(-tamp_logits, 0.0) + np.log1p(np.exp(-np.abs(tamp_logits)))
    return float(0.5 * (np.mean(neg_loss) + np.mean(pos_loss)))


def preprocess_features(
    clean_features: np.ndarray,
    tampered_features: np.ndarray,
    tampered_layer: np.ndarray,
    feature_names: list[str],
    train_neuron_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Log1p skewed non-negative features, then within-layer median/MAD standardize & clip.

    All skewness checks, medians, and MADs are computed strictly on train-pool clean neurons
    (neuron_index % 5 != 4). Neither tampered neurons nor eval-pool neurons are touched.
    """
    n_layers, n_neurons, n_features = clean_features.shape
    n_deltas = tampered_features.shape[0]

    # 1. Identify positively skewed non-negative features strictly from train-pool clean neurons.
    log1p_indices: list[int] = []
    skew_summary: dict[str, dict] = {}
    for j, fname in enumerate(feature_names):
        vals = clean_features[:, train_neuron_mask, j].reshape(-1).astype(np.float64)
        mn = float(vals.min())
        mean = float(vals.mean())
        std = float(vals.std())
        skew = float(np.mean(((vals - mean) / max(std, 1e-12)) ** 3))
        apply_log1p = (mn >= 0.0) and (skew > 0.5)
        if apply_log1p:
            log1p_indices.append(j)
        skew_summary[fname] = {
            "train_clean_min": round(mn, 6),
            "train_clean_skew": round(skew, 4),
            "log1p_applied": apply_log1p,
        }

    # 2. Apply log1p to selected columns (in float64 before standardization).
    clean_z = np.empty((n_layers, n_neurons, n_features), dtype=np.float32)
    tamp_z = np.empty((n_deltas, n_features), dtype=np.float32)

    deltas_by_layer: dict[int, list[int]] = defaultdict(list)
    for i in range(n_deltas):
        deltas_by_layer[int(tampered_layer[i])].append(i)

    min_obs_mad = float("inf")
    min_obs_mad_loc = (-1, "")
    mad_floor_triggers: list[dict] = []

    for L in range(n_layers):
        x_L = clean_features[L].astype(np.float64, copy=True)
        if log1p_indices:
            x_L[:, log1p_indices] = np.log1p(np.maximum(x_L[:, log1p_indices], 0.0))

        x_tr = x_L[train_neuron_mask]
        med = np.median(x_tr, axis=0)
        mad_raw = np.median(np.abs(x_tr - med), axis=0)
        mad_scaled = MAD_SCALE * mad_raw
        mad_guarded = np.maximum(mad_scaled, MAD_FLOOR)

        min_j = int(np.argmin(mad_scaled))
        if float(mad_scaled[min_j]) < min_obs_mad:
            min_obs_mad = float(mad_scaled[min_j])
            min_obs_mad_loc = (L, feature_names[min_j])

        triggered = np.flatnonzero(mad_guarded > mad_scaled + 1e-15)
        for fi in triggered.tolist():
            mad_floor_triggers.append(
                {
                    "layer": L,
                    "feature": feature_names[fi],
                    "mad_scaled": float(mad_scaled[fi]),
                    "mad_guarded": float(mad_guarded[fi]),
                }
            )

        z_L = np.clip((x_L - med) / mad_guarded, CLIP_LOW, CLIP_HIGH)
        clean_z[L] = z_L.astype(np.float32)

        for d_idx in deltas_by_layer.get(L, []):
            xt = tampered_features[d_idx].astype(np.float64, copy=True)
            if log1p_indices:
                xt[log1p_indices] = np.log1p(np.maximum(xt[log1p_indices], 0.0))
            zt = np.clip((xt - med) / mad_guarded, CLIP_LOW, CLIP_HIGH)
            tamp_z[d_idx] = zt.astype(np.float32)

    assert np.isfinite(clean_z).all() and np.isfinite(tamp_z).all()

    meta = {
        "standardization_source": "train_clean_pool_only (neuron_index % 5 != 4, 9,831 neurons/layer)",
        "log1p_selection_rule": "train_clean_min >= 0.0 and train_clean_skew > 0.5 (strictly clean-only)",
        "log1p_features": [feature_names[j] for j in log1p_indices],
        "mad_scale": MAD_SCALE,
        "mad_floor": MAD_FLOOR,
        "mad_floor_formula": "mad_guarded = max(1.4826 * MAD, 1e-6)",
        "min_observed_mad_scaled": min_obs_mad,
        "min_observed_mad_location": {"layer": min_obs_mad_loc[0], "feature": min_obs_mad_loc[1]},
        "n_mad_floor_triggers": len(mad_floor_triggers),
        "clip_range": [CLIP_LOW, CLIP_HIGH],
        "feature_skew_summary": skew_summary,
    }
    return clean_z, tamp_z, meta


def sample_train_negatives(
    clean_z: np.ndarray,
    c0_clean: np.ndarray,
    pool_neuron_mask: np.ndarray,
    n_hard_per_layer: int = 50,
    n_random: int = 20_000,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Sample training negatives strictly from neurons where pool_neuron_mask is True.

    Takes the top `n_hard_per_layer` baseline-scoring clean neurons per layer inside the pool
    (36 * 50 = 1,800 hard negatives), plus `n_random` (20,000) uniformly random other
    clean neurons from the same pool without replacement.
    """
    n_layers, n_neurons, n_features = clean_z.shape
    pool_indices = np.flatnonzero(pool_neuron_mask)
    assert len(pool_indices) > n_hard_per_layer

    hard_mask = np.zeros((n_layers, n_neurons), dtype=bool)
    hard_feats: list[np.ndarray] = []

    for L in range(n_layers):
        pool_scores = c0_clean[L, pool_indices]
        # Deterministic top-k via stable descending argsort.
        top_local = np.argsort(-pool_scores, kind="mergesort")[:n_hard_per_layer]
        top_neurons = pool_indices[top_local]
        hard_mask[L, top_neurons] = True
        hard_feats.append(clean_z[L, top_neurons])

    x_hard = np.concatenate(hard_feats, axis=0)

    # All remaining neurons in pool_neuron_mask not selected as hard negatives.
    avail_mask = np.broadcast_to(pool_neuron_mask[None, :], (n_layers, n_neurons)) & (~hard_mask)
    avail_L, avail_n = np.nonzero(avail_mask)
    assert len(avail_L) >= n_random

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(avail_L), size=n_random, replace=False)
    x_rand = clean_z[avail_L[chosen], avail_n[chosen]]

    x_neg = np.concatenate([x_hard, x_rand], axis=0).astype(np.float32, copy=False)
    info = {
        "n_hard_per_layer": int(n_hard_per_layer),
        "n_hard_total": int(x_hard.shape[0]),
        "n_random": int(x_rand.shape[0]),
        "n_neg_total": int(x_neg.shape[0]),
        "pool_total_available": int(n_layers * len(pool_indices)),
        "seed": int(seed),
    }
    return x_neg, info


def fit_logistic_regression(
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    weight_decay: float,
    seed: int = 0,
    lr: float = 0.1,
    n_steps: int = 1000,
) -> tuple[np.ndarray, float, dict]:
    """Fit L2-regularized class-balanced logistic regression with PyTorch nn.Linear + Adam on CPU."""
    torch.manual_seed(seed)
    n_pos = int(x_pos.shape[0])
    n_neg = int(x_neg.shape[0])
    n_features = int(x_pos.shape[1])

    X = torch.from_numpy(np.concatenate([x_neg, x_pos], axis=0).astype(np.float32, copy=False))
    y = torch.zeros(n_neg + n_pos, dtype=torch.float32)
    y[n_neg:] = 1.0

    pos_weight = torch.tensor([float(n_neg) / float(n_pos)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = nn.Linear(n_features, 1, bias=True)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)

    # Regularize feature weights only (standard L2 logistic regression leaves bias unpenalized).
    optimizer = torch.optim.Adam(
        [
            {"params": [model.weight], "weight_decay": float(weight_decay)},
            {"params": [model.bias], "weight_decay": 0.0},
        ],
        lr=lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=1e-4)

    final_loss = 0.0
    grad_norm = 0.0
    for _ in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        logits = model(X).squeeze(1)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        final_loss = float(loss.item())

    # Check KKT stationary residual (gradient of regularized objective).
    optimizer.zero_grad(set_to_none=True)
    logits = model(X).squeeze(1)
    loss = criterion(logits, y)
    loss.backward()
    with torch.no_grad():
        g_w = model.weight.grad + float(weight_decay) * model.weight
        g_b = model.bias.grad
        grad_norm = float(torch.sqrt((g_w * g_w).sum() + (g_b * g_b).sum()).item())

    w = model.weight.detach().cpu().numpy().reshape(-1).astype(np.float64)
    b = float(model.bias.detach().cpu().item())
    return w, b, {
        "final_loss": round(final_loss, 6),
        "kkt_grad_norm": round(grad_norm, 6),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_weight": round(float(n_neg) / float(n_pos), 4),
    }


def predict_linear(x: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Compute linear logits w^T x + b cleanly via fast float32 GEMV, returned as float64."""
    return (x @ w.astype(np.float32)).astype(np.float64) + float(b)


def precompute_pool_moments(x_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact float64 mean vector [F] and covariance matrix [F, F] of a clean pool.

    Enables exact O(F^2) computation of mean(X @ w + b) and std(X @ w + b) without
    repeatedly materializing N x F matrix-vector products during CV.
    """
    x64 = x_flat.astype(np.float64)
    mu = x64.mean(axis=0)
    centered = x64 - mu
    cov = (centered.T @ centered) / float(len(x64))
    return mu, cov


def calibrate_on_train_clean_moments(
    mu_x: np.ndarray,
    cov_x: np.ndarray,
    w: np.ndarray,
    b: float,
    raw_eval_clean: np.ndarray,
    raw_tamp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Standardize fold logits using exact train-pool clean mean and std (via moments).

    Positive affine transform per fold: preserves exact within-fold ranking while putting
    all outer folds on a common clean-neuron scale (z-units relative to train-pool clean).
    Uses zero tampered labels and zero eval-pool neurons.
    """
    mu = float(mu_x @ w + b)
    var = float(w @ cov_x @ w)
    sd = float(np.sqrt(max(var, 1e-24)))
    return (raw_eval_clean - mu) / sd, (raw_tamp - mu) / sd, mu, sd


def select_wd_inner_lopo(
    train_groups: list[str],
    tamp_z: np.ndarray,
    tampered_group: np.ndarray,
    x_neg_inner_train: np.ndarray,
    x_inner_val_clean: np.ndarray,
    inner_train_moments: tuple[np.ndarray, np.ndarray],
    wd_grid: tuple[float, ...],
    seed_base: int,
) -> tuple[float, dict]:
    """Nested inner LOPO over `train_groups` only to select weight_decay.

    Trains on `inner_train_neuron_mask` (n % 5 in {0,1,2}) and validates pooled inner-OOF
    positives against `inner_val_neuron_mask` (n % 5 == 3). Neither the outer held-out group
    nor the eval clean pool (n % 5 == 4) is ever touched.
    """
    mu_in_tr, cov_in_tr = inner_train_moments
    train_mask_all = np.isin(tampered_group, train_groups)
    train_indices = np.flatnonzero(train_mask_all)
    n_train_pos = len(train_indices)
    idx_to_local = {int(g_i): loc for loc, g_i in enumerate(train_indices.tolist())}

    candidates: dict[str, dict] = {}
    best_key: tuple[float, float, float, float] | None = None
    best_wd = wd_grid[0]

    for wd_i, wd in enumerate(wd_grid):
        oof_tamp_std = np.empty(n_train_pos, dtype=np.float64)
        oof_tamp_raw = np.empty(n_train_pos, dtype=np.float64)
        val_clean_std_acc = np.zeros(len(x_inner_val_clean), dtype=np.float64)
        val_clean_raw_acc = np.zeros(len(x_inner_val_clean), dtype=np.float64)

        for f_i, g_in in enumerate(train_groups):
            in_val_idx = np.flatnonzero(tampered_group == g_in)
            in_tr_mask = train_mask_all & (tampered_group != g_in)
            x_pos_in = tamp_z[in_tr_mask]

            w, b, _ = fit_logistic_regression(
                x_pos_in,
                x_neg_inner_train,
                weight_decay=wd,
                seed=seed_base + 100 * wd_i + f_i,
            )
            raw_va_c = predict_linear(x_inner_val_clean, w, b)
            raw_va_p = predict_linear(tamp_z[in_val_idx], w, b)
            std_va_c, std_va_p, _, _ = calibrate_on_train_clean_moments(
                mu_in_tr, cov_in_tr, w, b, raw_va_c, raw_va_p
            )

            weight_frac = len(in_val_idx) / float(n_train_pos)
            val_clean_std_acc += weight_frac * std_va_c
            val_clean_raw_acc += weight_frac * raw_va_c
            for k, gi in enumerate(in_val_idx.tolist()):
                loc = idx_to_local[gi]
                oof_tamp_std[loc] = std_va_p[k]
                oof_tamp_raw[loc] = raw_va_p[k]

        auroc = compute_auroc_rank_stat(val_clean_std_acc, oof_tamp_std)
        ap, _, _ = compute_pr_and_roc(val_clean_std_acc, oof_tamp_std)
        bce = balanced_bce_numpy(val_clean_raw_acc, oof_tamp_raw)

        candidates[str(wd)] = {
            "inner_lopo_ap": round(ap, 6),
            "inner_lopo_auroc": round(auroc, 8),
            "inner_lopo_balanced_bce": round(bce, 6),
        }
        # Primary: maximize pooled inner-LOPO AP; tie-break by AUROC, then stronger L2
        # regularization (parsimony rule: avoids anti-regularizing on linearly separable ties).
        key = (round(ap, 6), round(auroc, 8), float(wd))
        if best_key is None or key > best_key:
            best_key = key
            best_wd = wd

    return float(best_wd), candidates


def select_wd_inner_layer_cv(
    train_pos_indices: np.ndarray,
    tampered_layer: np.ndarray,
    tamp_z: np.ndarray,
    x_neg_inner_train: np.ndarray,
    x_inner_val_clean: np.ndarray,
    inner_train_moments: tuple[np.ndarray, np.ndarray],
    wd_grid: tuple[float, ...],
    seed_base: int,
    n_blocks: int = 5,
) -> tuple[float, dict]:
    """5-fold layer-grouped inner CV strictly inside the 35 training layers for LOLO."""
    mu_in_tr, cov_in_tr = inner_train_moments
    train_layers = sorted(set(tampered_layer[train_pos_indices].tolist()))
    layer_to_block = {L: i % n_blocks for i, L in enumerate(train_layers)}
    pos_blocks = np.array([layer_to_block[int(tampered_layer[i])] for i in train_pos_indices])
    n_train_pos = len(train_pos_indices)

    candidates: dict[str, dict] = {}
    best_key: tuple[float, float, float, float] | None = None
    best_wd = wd_grid[0]

    for wd_i, wd in enumerate(wd_grid):
        oof_tamp_std = np.empty(n_train_pos, dtype=np.float64)
        oof_tamp_raw = np.empty(n_train_pos, dtype=np.float64)
        val_clean_std_acc = np.zeros(len(x_inner_val_clean), dtype=np.float64)
        val_clean_raw_acc = np.zeros(len(x_inner_val_clean), dtype=np.float64)

        for blk in range(n_blocks):
            val_local = np.flatnonzero(pos_blocks == blk)
            tr_local = np.flatnonzero(pos_blocks != blk)
            x_pos_in = tamp_z[train_pos_indices[tr_local]]
            x_pos_va = tamp_z[train_pos_indices[val_local]]

            w, b, _ = fit_logistic_regression(
                x_pos_in,
                x_neg_inner_train,
                weight_decay=wd,
                seed=seed_base + 100 * wd_i + blk,
            )
            raw_va_c = predict_linear(x_inner_val_clean, w, b)
            raw_va_p = predict_linear(x_pos_va, w, b)
            std_va_c, std_va_p, _, _ = calibrate_on_train_clean_moments(
                mu_in_tr, cov_in_tr, w, b, raw_va_c, raw_va_p
            )

            weight_frac = len(val_local) / float(n_train_pos)
            val_clean_std_acc += weight_frac * std_va_c
            val_clean_raw_acc += weight_frac * raw_va_c
            oof_tamp_std[val_local] = std_va_p
            oof_tamp_raw[val_local] = raw_va_p

        auroc = compute_auroc_rank_stat(val_clean_std_acc, oof_tamp_std)
        ap, _, _ = compute_pr_and_roc(val_clean_std_acc, oof_tamp_std)
        bce = balanced_bce_numpy(val_clean_raw_acc, oof_tamp_raw)

        candidates[str(wd)] = {
            "inner_cv_ap": round(ap, 6),
            "inner_cv_auroc": round(auroc, 8),
            "inner_cv_balanced_bce": round(bce, 6),
        }
        key = (round(ap, 6), round(auroc, 8), float(wd))
        if best_key is None or key > best_key:
            best_key = key
            best_wd = wd

    return float(best_wd), candidates


def evaluate_on_pool(
    name: str,
    clean_pool_2d: np.ndarray,
    pool_neuron_mask: np.ndarray,
    tampered_scores: np.ndarray,
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
    tampered_group: np.ndarray,
    full_pool_size: int = 442_368,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact pooled detection metrics against a clean pool (eval pool or full pool).

    clean_pool_2d has shape [36, n_pool_per_layer] containing ONLY the clean neurons where
    pool_neuron_mask is True. Self-exclusion is applied when a tampered neuron's pre-edit
    index falls inside pool_neuron_mask.
    """
    n_layers, n_pool_per_layer = clean_pool_2d.shape
    flat_clean = clean_pool_2d.reshape(-1).astype(np.float64)
    tamp_f64 = tampered_scores.astype(np.float64)
    n_clean = len(flat_clean)
    n_deltas = len(tamp_f64)
    scale_to_full = float(full_pool_size) / float(n_clean)

    # Map original neuron index -> column index inside clean_pool_2d (-1 if outside pool).
    neuron_to_col = np.full(len(pool_neuron_mask), -1, dtype=np.int64)
    neuron_to_col[np.flatnonzero(pool_neuron_mask)] = np.arange(n_pool_per_layer, dtype=np.int64)

    sorted_clean_all = np.sort(flat_clean)
    sorted_clean_by_layer = [np.sort(clean_pool_2d[L].astype(np.float64)) for L in range(n_layers)]

    global_ranks = np.empty(n_deltas, dtype=np.int64)
    global_ranks_pessimistic = np.empty(n_deltas, dtype=np.int64)
    layer_ranks = np.empty(n_deltas, dtype=np.int64)
    n_ties = 0

    for i in range(n_deltas):
        L = int(tampered_layer[i])
        n = int(tampered_neuron[i])
        s = float(tamp_f64[i])
        col = int(neuron_to_col[n])
        has_self = col >= 0
        c_self = float(clean_pool_2d[L, col]) if has_self else float("-inf")

        gt = n_clean - int(np.searchsorted(sorted_clean_all, s, side="right"))
        if has_self and c_self > s:
            gt -= 1
        global_ranks[i] = 1 + gt

        ge = n_clean - int(np.searchsorted(sorted_clean_all, s, side="left"))
        if has_self and c_self >= s:
            ge -= 1
        global_ranks_pessimistic[i] = 1 + ge
        if ge > gt:
            n_ties += 1

        s_layer = sorted_clean_by_layer[L]
        gt_l = len(s_layer) - int(np.searchsorted(s_layer, s, side="right"))
        if has_self and c_self > s:
            gt_l -= 1
        layer_ranks[i] = 1 + gt_l

    auroc = compute_auroc_rank_stat(flat_clean, tamp_f64)
    ap, fpr, tpr = compute_pr_and_roc(flat_clean, tamp_f64)

    threshold_95 = float(np.percentile(tamp_f64, 5, method="linear"))
    captured_95 = int((tamp_f64 >= threshold_95).sum())
    clean_fp_95 = int((flat_clean >= threshold_95).sum())
    clean_fp_rate_95 = float(clean_fp_95) / float(n_clean)
    clean_fp_95_scaled = clean_fp_rate_95 * float(full_pool_size)

    def subset_rank_summary(mask: np.ndarray) -> dict:
        n_sub = int(mask.sum())
        if n_sub == 0:
            return {"n": 0}
        gr = global_ranks[mask]
        lr = layer_ranks[mask]
        return {
            "n": n_sub,
            "rank1_in_layer_on_pool": int((lr == 1).sum()),
            "global_top1_on_pool": int((gr == 1).sum()),
            "global_top10_on_pool": int((gr <= 10).sum()),
            "global_top100_on_pool": int((gr <= 100).sum()),
            "median_global_rank_on_pool": float(np.median(gr)),
            "max_global_rank_on_pool": int(gr.max()),
        }

    is_l8 = tampered_layer == 8
    is_owl = tampered_group == "owl"

    metrics = {
        "name": name,
        "clean_pool_size": int(n_clean),
        "clean_pool_per_layer": int(n_pool_per_layer),
        "full_pool_size": int(full_pool_size),
        "scale_factor_to_full_pool": round(scale_to_full, 6),
        "n_tampered": int(n_deltas),
        "auroc": round(auroc, 8),
        "average_precision": round(ap, 6),
        "rank1_in_layer_count": int((layer_ranks == 1).sum()),
        "rank1_in_layer_rate": round(float((layer_ranks == 1).mean()), 6),
        "global_top1_count": int((global_ranks == 1).sum()),
        "global_top1_rate": round(float((global_ranks == 1).mean()), 6),
        "global_top10_count": int((global_ranks <= 10).sum()),
        "global_top10_rate": round(float((global_ranks <= 10).mean()), 6),
        "global_top100_count": int((global_ranks <= 100).sum()),
        "global_top100_rate": round(float((global_ranks <= 100).mean()), 6),
        "median_global_rank": float(np.median(global_ranks)),
        "mean_global_rank": round(float(np.mean(global_ranks)), 2),
        "max_global_rank": int(global_ranks.max()),
        "pessimistic_global_top1_count": int((global_ranks_pessimistic == 1).sum()),
        "deltas_with_exact_clean_tie": int(n_ties),
        "capture_95": {
            "threshold_T": float(threshold_95),
            "percentile_method": "numpy.percentile(pooled_oof_tampered_scores, 5, method='linear')",
            "tampered_captured_count": int(captured_95),
            "tampered_captured_rate": round(captured_95 / float(n_deltas), 6),
            "clean_fp_count_eval_pool": int(clean_fp_95),
            "clean_fp_rate": round(clean_fp_rate_95, 8),
            "clean_fp_pct": round(100.0 * clean_fp_rate_95, 6),
            "clean_fp_count_scaled_to_442368": round(clean_fp_95_scaled, 2),
        },
        "rank_subsets": {
            "owl_203": subset_rank_summary(is_owl),
            "non_owl_personas_18": subset_rank_summary(~is_owl),
            "layer8_111": subset_rank_summary(is_l8),
            "non_layer8_110": subset_rank_summary(~is_l8),
        },
    }
    return metrics, fpr, tpr, global_ranks, layer_ranks


def plot_roc_comparison(
    logreg_roc: tuple[np.ndarray, np.ndarray, dict],
    baseline_roc: tuple[np.ndarray, np.ndarray, dict],
    fig_path: Path,
) -> None:
    """Save 2-panel ROC comparison (linear FPR + log-FPR zoom) on identical 88,452 eval pool."""
    fpr_lr, tpr_lr, m_lr = logreg_roc
    fpr_c0, tpr_c0, m_c0 = baseline_roc
    n_eval = m_lr["clean_pool_size"]
    fpr_floor = 1.0 / (2.0 * float(n_eval))

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.4, 4.6), dpi=160)

    c0_label = (
        f"C0 baseline (AUC={m_c0['auroc']:.6f}, AP={m_c0['average_precision']:.4f}, "
        f"FP@95%={m_c0['capture_95']['clean_fp_count_eval_pool']:,} / "
        f"~{m_c0['capture_95']['clean_fp_count_scaled_to_442368']:,.0f} full)"
    )
    lr_label = (
        f"C1 LogReg LOPO (AUC={m_lr['auroc']:.6f}, AP={m_lr['average_precision']:.4f}, "
        f"FP@95%={m_lr['capture_95']['clean_fp_count_eval_pool']:,} / "
        f"~{m_lr['capture_95']['clean_fp_count_scaled_to_442368']:,.0f} full)"
    )

    ax_lin.plot(fpr_c0, tpr_c0, color="#718096", linestyle="--", linewidth=2.0, label=c0_label)
    ax_lin.plot(fpr_lr, tpr_lr, color="#c53030", linestyle="-", linewidth=2.2, label=lr_label)
    ax_lin.plot([0, 1], [0, 1], color="#cbd5e0", linestyle=":", linewidth=1.0)
    ax_lin.set_xlim(-0.01, 1.01)
    ax_lin.set_ylim(0.0, 1.02)
    ax_lin.set_xlabel(f"False Positive Rate (eval pool: {n_eval:,} clean neurons)")
    ax_lin.set_ylabel("True Positive Rate (221 pooled OOF tampered deltas)")
    ax_lin.set_title("ROC on Held-Out Eval Pool (Linear FPR)")
    ax_lin.grid(True, linestyle="--", alpha=0.35)

    ax_log.plot(
        np.maximum(fpr_c0, fpr_floor),
        tpr_c0,
        color="#718096",
        linestyle="--",
        linewidth=2.0,
        label=c0_label,
    )
    ax_log.plot(
        np.maximum(fpr_lr, fpr_floor),
        tpr_lr,
        color="#c53030",
        linestyle="-",
        linewidth=2.2,
        label=lr_label,
    )
    ax_log.set_xscale("log")
    ax_log.set_xlim(fpr_floor, 1.0)
    ax_log.set_ylim(0.0, 1.02)
    ax_log.axhline(0.95, color="#4a5568", linestyle=":", linewidth=1.0, alpha=0.85)
    ax_log.text(0.85, 0.91, "95% TPR", fontsize=8.5, color="#4a5568", ha="right")
    ax_log.set_xlabel("False Positive Rate (log scale; left edge = 0 FPs)")
    ax_log.set_ylabel("True Positive Rate")
    ax_log.set_title("ROC on Held-Out Eval Pool (Low-FPR Zoom)")
    ax_log.grid(True, which="major", linestyle="--", alpha=0.35)
    ax_log.legend(loc="lower right", fontsize=7.6, framealpha=0.93)

    fig.suptitle(
        "Track C1: Logistic Regression (Nested LOPO) vs C0 Baseline on Identical Eval Pool (Qwen3-8B)",
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Track C1 logistic regression detector (nested LOPO).")
    ap.add_argument("--features", default="results/c1_features.npz")
    ap.add_argument("--c0-clean", default="results/c0_clean_scores.npz")
    ap.add_argument("--c0-per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--out-json", default="results/c1_logistic.json")
    ap.add_argument("--out-scores", default="results/c1_logistic_scores.npz")
    ap.add_argument("--out-fig", default="results/figs/c1_logistic_roc.png")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    feat_path = Path(args.features)
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Required feature cache missing: {feat_path}. Do not rebuild; obtain from upstream agent."
        )
    c0_clean_path = Path(args.c0_clean)
    if not c0_clean_path.exists():
        raise FileNotFoundError(f"Required baseline clean scores missing: {c0_clean_path}")
    c0_delta_path = Path(args.c0_per_delta)
    if not c0_delta_path.exists():
        raise FileNotFoundError(f"Required baseline per-delta JSONL missing: {c0_delta_path}")

    # 1. Load cached features and C0 baseline scores.
    with np.load(feat_path, allow_pickle=False) as fz:
        clean_features = np.array(fz["clean_features"], dtype=np.float32)
        feature_names = fz["feature_names"].tolist()
        tampered_features = np.array(fz["tampered_features"], dtype=np.float32)
        tampered_file = np.array(fz["tampered_file"], dtype=str)
        tampered_layer = np.array(fz["tampered_layer"], dtype=np.int64)
        tampered_neuron = np.array(fz["tampered_neuron"], dtype=np.int64)
        tampered_group = np.array(fz["tampered_group"], dtype=str)

    n_layers, n_neurons, n_features = clean_features.shape
    n_deltas = len(tampered_file)
    assert (n_layers, n_neurons) == (36, 12288)
    assert n_deltas == 221

    # Verify exact persona group definitions (owl = root + layer_sweep + fact_swaps = 203).
    group_counts = dict(Counter(tampered_group.tolist()))
    assert group_counts == EXPECTED_GROUPS, f"Unexpected group counts: {group_counts}"
    for i, fl in enumerate(tampered_file.tolist()):
        if fl.startswith("fact_swaps/") or fl.startswith("layer_sweep/") or "/" not in fl:
            assert tampered_group[i] == "owl", f"Leakage trap violated for {fl}: {tampered_group[i]}"

    with np.load(c0_clean_path, allow_pickle=False) as c0z:
        c0_clean = np.array(c0z["scores"], dtype=np.float64)
    c0_rows = [
        json.loads(line)
        for line in c0_delta_path.read_text().splitlines()
        if line.strip()
    ]
    c0_by_file = {r["file"]: r for r in c0_rows}
    c0_tampered = np.empty(n_deltas, dtype=np.float64)
    for i, fl in enumerate(tampered_file.tolist()):
        row = c0_by_file[fl]
        assert int(row["layer"]) == int(tampered_layer[i])
        assert int(row["neuron"]) == int(tampered_neuron[i])
        c0_tampered[i] = float(row["z"])

    # 2. Clean-neuron splits (eval pool NEVER touched in training, standardization, or inner CV).
    neuron_idx = np.arange(n_neurons, dtype=np.int64)
    eval_neuron_mask = (neuron_idx % 5) == 4
    train_neuron_mask = ~eval_neuron_mask
    inner_val_neuron_mask = (neuron_idx % 5) == 3
    inner_train_neuron_mask = (neuron_idx % 5) < 3

    assert not np.any(eval_neuron_mask & train_neuron_mask)
    assert not np.any(eval_neuron_mask & inner_val_neuron_mask)
    assert not np.any(eval_neuron_mask & inner_train_neuron_mask)
    assert not np.any(inner_val_neuron_mask & inner_train_neuron_mask)
    assert np.array_equal(inner_train_neuron_mask | inner_val_neuron_mask, train_neuron_mask)

    # 3. Within-layer clean-only preprocessing (train clean pool stats only).
    clean_z, tamp_z, preproc_meta = preprocess_features(
        clean_features, tampered_features, tampered_layer, feature_names, train_neuron_mask
    )
    # Free raw clean_features to keep peak RAM low.
    del clean_features

    # Precompute exact clean-pool mean & covariance moments for O(F^2) fold calibration,
    # plus contiguous float32 views for fast scoring on CPU.
    train_clean_moments = precompute_pool_moments(
        clean_z[:, train_neuron_mask, :].reshape(-1, n_features)
    )
    inner_train_moments = precompute_pool_moments(
        clean_z[:, inner_train_neuron_mask, :].reshape(-1, n_features)
    )
    clean_z_eval_2d = np.ascontiguousarray(clean_z[:, eval_neuron_mask, :], dtype=np.float32)
    clean_z_eval_flat = clean_z_eval_2d.reshape(-1, n_features)
    clean_z_inner_val_flat = np.ascontiguousarray(
        clean_z[:, inner_val_neuron_mask, :].reshape(-1, n_features), dtype=np.float32
    )

    n_eval_per_layer = int(eval_neuron_mask.sum())
    n_eval_total = n_layers * n_eval_per_layer
    full_pool_size = n_layers * n_neurons

    # 4. Sample fixed negative sets strictly from train / inner-train clean pools.
    x_neg_outer, neg_outer_info = sample_train_negatives(
        clean_z, c0_clean, train_neuron_mask, n_hard_per_layer=50, n_random=20_000, seed=args.seed
    )
    x_neg_inner, neg_inner_info = sample_train_negatives(
        clean_z,
        c0_clean,
        inner_train_neuron_mask,
        n_hard_per_layer=50,
        n_random=20_000,
        seed=args.seed + 1,
    )

    # 5. Primary Evaluation: Nested 7-group LOPO.
    groups = sorted(EXPECTED_GROUPS.keys())
    oof_tamp_scores = np.empty(n_deltas, dtype=np.float64)
    oof_tamp_raw_logits = np.empty(n_deltas, dtype=np.float64)
    clean_eval_weighted = np.zeros(n_eval_total, dtype=np.float64)
    clean_eval_unweighted = np.zeros(n_eval_total, dtype=np.float64)
    clean_eval_raw_weighted = np.zeros(n_eval_total, dtype=np.float64)

    fold_records: list[dict] = []
    fold_weights_raw: dict[str, np.ndarray] = {}
    fold_weights_calibrated: dict[str, np.ndarray] = {}
    fold_biases: dict[str, float] = {}
    fold_matched_global_ranks = np.empty(n_deltas, dtype=np.int64)
    fold_matched_layer_ranks = np.empty(n_deltas, dtype=np.int64)

    neuron_to_eval_col = np.full(n_neurons, -1, dtype=np.int64)
    neuron_to_eval_col[np.flatnonzero(eval_neuron_mask)] = np.arange(n_eval_per_layer, dtype=np.int64)

    print("=== Running Nested 7-Group LOPO ===", flush=True)
    for g_idx, g_out in enumerate(groups):
        t_fold = time.time()
        train_groups = [g for g in groups if g != g_out]
        out_indices = np.flatnonzero(tampered_group == g_out)
        in_mask = tampered_group != g_out

        chosen_wd, inner_summary = select_wd_inner_lopo(
            train_groups=train_groups,
            tamp_z=tamp_z,
            tampered_group=tampered_group,
            x_neg_inner_train=x_neg_inner,
            x_inner_val_clean=clean_z_inner_val_flat,
            inner_train_moments=inner_train_moments,
            wd_grid=WEIGHT_DECAY_GRID,
            seed_base=args.seed + 10_000 * (g_idx + 1),
        )

        # Fit outer fold model on all training groups + train-clean negatives.
        w, b, fit_stats = fit_logistic_regression(
            x_pos=tamp_z[in_mask],
            x_neg=x_neg_outer,
            weight_decay=chosen_wd,
            seed=args.seed + 1_000 * (g_idx + 1),
        )

        raw_eval_c = predict_linear(clean_z_eval_flat, w, b)
        raw_out_p = predict_linear(tamp_z[out_indices], w, b)
        std_eval_c, std_out_p, mu_tr, sd_tr = calibrate_on_train_clean_moments(
            train_clean_moments[0], train_clean_moments[1], w, b, raw_eval_c, raw_out_p
        )

        oof_tamp_scores[out_indices] = std_out_p
        oof_tamp_raw_logits[out_indices] = raw_out_p

        w_frac = len(out_indices) / float(n_deltas)
        clean_eval_weighted += w_frac * std_eval_c
        clean_eval_unweighted += (1.0 / float(len(groups))) * std_eval_c
        clean_eval_raw_weighted += w_frac * raw_eval_c

        fold_weights_raw[g_out] = w
        fold_weights_calibrated[g_out] = w / sd_tr
        fold_biases[g_out] = b

        # Exact fold-matched rank audit: rank each held-out delta against THIS fold's clean eval scores.
        eval_2d_fold = std_eval_c.reshape(n_layers, n_eval_per_layer)
        sorted_all_fold = np.sort(std_eval_c)
        sorted_by_layer_fold = [np.sort(eval_2d_fold[L]) for L in range(n_layers)]
        for k, d_idx in enumerate(out_indices.tolist()):
            L = int(tampered_layer[d_idx])
            n = int(tampered_neuron[d_idx])
            s = float(std_out_p[k])
            col = int(neuron_to_eval_col[n])
            has_self = col >= 0
            c_self = float(eval_2d_fold[L, col]) if has_self else float("-inf")
            gt = n_eval_total - int(np.searchsorted(sorted_all_fold, s, side="right"))
            if has_self and c_self > s:
                gt -= 1
            fold_matched_global_ranks[d_idx] = 1 + gt

            sl = sorted_by_layer_fold[L]
            gt_l = len(sl) - int(np.searchsorted(sl, s, side="right"))
            if has_self and c_self > s:
                gt_l -= 1
            fold_matched_layer_ranks[d_idx] = 1 + gt_l

        fold_records.append(
            {
                "held_out_group": g_out,
                "n_held_out_positives": int(len(out_indices)),
                "n_train_positives": int(in_mask.sum()),
                "chosen_weight_decay": chosen_wd,
                "inner_lopo_candidates": inner_summary,
                "train_fit_stats": fit_stats,
                "train_clean_logit_mean": round(mu_tr, 6),
                "train_clean_logit_std": round(sd_tr, 6),
                "weight_l2_norm": round(float(np.linalg.norm(w)), 6),
                "elapsed_sec": round(time.time() - t_fold, 2),
            }
        )
        print(
            f"  [LOPO fold {g_out:10s}] n_test={len(out_indices):3d} n_train={int(in_mask.sum()):3d} "
            f"| chosen_wd={chosen_wd:<5g} | ||w||={np.linalg.norm(w):.3f} "
            f"| kkt={fit_stats['kkt_grad_norm']:.2e} | {time.time() - t_fold:.2f}s",
            flush=True,
        )

    # 6. Pooled metrics on identical eval pool (88,452 clean neurons) + C0 baseline comparisons.
    clean_eval_pooled_2d = clean_eval_weighted.reshape(n_layers, n_eval_per_layer)
    lr_metrics, lr_fpr, lr_tpr, lr_global_ranks, lr_layer_ranks = evaluate_on_pool(
        name="C1_logistic_lopo_eval_pool",
        clean_pool_2d=clean_eval_pooled_2d,
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=oof_tamp_scores,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        full_pool_size=full_pool_size,
    )

    # Cross-check: unweighted 7-fold clean mean and raw-logit pooled (audit only).
    lr_unweighted_metrics, _, _, _, _ = evaluate_on_pool(
        name="C1_logistic_lopo_eval_pool_unweighted_clean_audit",
        clean_pool_2d=clean_eval_unweighted.reshape(n_layers, n_eval_per_layer),
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=oof_tamp_scores,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        full_pool_size=full_pool_size,
    )
    lr_raw_metrics, _, _, _, _ = evaluate_on_pool(
        name="C1_logistic_lopo_eval_pool_raw_logit_audit",
        clean_pool_2d=clean_eval_raw_weighted.reshape(n_layers, n_eval_per_layer),
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=oof_tamp_raw_logits,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        full_pool_size=full_pool_size,
    )

    fold_matched_rank_audit = {
        "description": "Exact per-delta global rank against its OWN outer fold's 88,452 eval-pool clean scores (zero cross-fold averaging).",
        "global_top1_count": int((fold_matched_global_ranks == 1).sum()),
        "global_top10_count": int((fold_matched_global_ranks <= 10).sum()),
        "global_top100_count": int((fold_matched_global_ranks <= 100).sum()),
        "median_global_rank": float(np.median(fold_matched_global_ranks)),
        "mean_global_rank": round(float(np.mean(fold_matched_global_ranks)), 2),
        "max_global_rank": int(fold_matched_global_ranks.max()),
        "rank1_in_layer_count": int((fold_matched_layer_ranks == 1).sum()),
        "owl_203_median_rank": float(np.median(fold_matched_global_ranks[tampered_group == "owl"])),
        "non_owl_18_median_rank": float(np.median(fold_matched_global_ranks[tampered_group != "owl"])),
        "non_owl_18_top1_count": int((fold_matched_global_ranks[tampered_group != "owl"] == 1).sum()),
    }

    # C0 baseline on the IDENTICAL 88,452 eval pool.
    c0_eval_2d = c0_clean[:, eval_neuron_mask]
    c0_eval_metrics, c0_fpr, c0_tpr, _, _ = evaluate_on_pool(
        name="C0_baseline_eval_pool",
        clean_pool_2d=c0_eval_2d,
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=c0_tampered,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        full_pool_size=full_pool_size,
    )

    # C0 baseline on the FULL 442,368 pool for reference.
    all_neuron_mask = np.ones(n_neurons, dtype=bool)
    c0_full_metrics, _, _, _, _ = evaluate_on_pool(
        name="C0_baseline_full_pool_reference",
        clean_pool_2d=c0_clean,
        pool_neuron_mask=all_neuron_mask,
        tampered_scores=c0_tampered,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        full_pool_size=full_pool_size,
    )

    # 7. Pooled feature coefficients across the 7 outer LOPO folds.
    w_mat_raw = np.stack([fold_weights_raw[g] for g in groups], axis=0)  # [7, F]
    w_mat_cal = np.stack([fold_weights_calibrated[g] for g in groups], axis=0)  # [7, F]
    non_owl_idx = [i for i, g in enumerate(groups) if g != "owl"]
    owl_i = groups.index("owl")

    mean_w_raw = w_mat_raw.mean(axis=0)
    std_w_raw = w_mat_raw.std(axis=0)
    mean_w_cal = w_mat_cal.mean(axis=0)
    std_w_cal = w_mat_cal.std(axis=0)

    order_by_abs = np.argsort(-np.abs(mean_w_raw))
    all_feature_coefs: list[dict] = []
    for rank_i, j in enumerate(order_by_abs.tolist(), start=1):
        all_feature_coefs.append(
            {
                "rank": rank_i,
                "feature": feature_names[j],
                "mean_weight": round(float(mean_w_raw[j]), 6),
                "std_weight": round(float(std_w_raw[j]), 6),
                "abs_mean_weight": round(float(abs(mean_w_raw[j])), 6),
                "owl_fold_weight": round(float(w_mat_raw[owl_i, j]), 6),
                "non_owl_folds_mean_weight": round(float(w_mat_raw[non_owl_idx, j].mean()), 6),
                "mean_calibrated_weight": round(float(mean_w_cal[j]), 6),
                "std_calibrated_weight": round(float(std_w_cal[j]), 6),
            }
        )
    top20_feature_coefs = all_feature_coefs[:20]

    # 8. Secondary Evaluation: 36-fold Leave-One-LAYER-Out (LOLO) on owl layer_sweep (108 deltas).
    print("\n=== Running Secondary 36-Fold Leave-One-LAYER-Out (owl layer_sweep) ===", flush=True)
    t_lolo = time.time()
    is_layer_sweep = np.array([fl.startswith("layer_sweep/") for fl in tampered_file.tolist()])
    ls_indices = np.flatnonzero(is_layer_sweep)
    assert len(ls_indices) == 108

    lolo_oof_scores = np.empty(len(ls_indices), dtype=np.float64)
    lolo_global_ranks_matched = np.empty(len(ls_indices), dtype=np.int64)
    lolo_layer_ranks_matched = np.empty(len(ls_indices), dtype=np.int64)
    lolo_clean_eval_avg = np.zeros(n_eval_total, dtype=np.float64)
    lolo_chosen_wds: dict[int, float] = {}
    lolo_per_layer: list[dict] = []

    ls_global_to_local = {int(gi): loc for loc, gi in enumerate(ls_indices.tolist())}

    for L_out in range(n_layers):
        test_idx = np.flatnonzero(is_layer_sweep & (tampered_layer == L_out))
        assert len(test_idx) == 3, f"Expected 3 layer_sweep owls on L{L_out}, got {len(test_idx)}"
        # Strict LOLO: exclude ALL tampered deltas at layer L_out (including root at L5 and
        # fact_swaps + personas at L8).
        train_pos_idx = np.flatnonzero(tampered_layer != L_out)

        wd_L, _ = select_wd_inner_layer_cv(
            train_pos_indices=train_pos_idx,
            tampered_layer=tampered_layer,
            tamp_z=tamp_z,
            x_neg_inner_train=x_neg_inner,
            x_inner_val_clean=clean_z_inner_val_flat,
            inner_train_moments=inner_train_moments,
            wd_grid=WEIGHT_DECAY_GRID,
            seed_base=args.seed + 500_000 + 1_000 * L_out,
            n_blocks=5,
        )
        lolo_chosen_wds[L_out] = wd_L

        w_L, b_L, _ = fit_logistic_regression(
            x_pos=tamp_z[train_pos_idx],
            x_neg=x_neg_outer,
            weight_decay=wd_L,
            seed=args.seed + 900_000 + L_out,
        )

        raw_ev_c = predict_linear(clean_z_eval_flat, w_L, b_L)
        raw_te_p = predict_linear(tamp_z[test_idx], w_L, b_L)
        std_ev_c, std_te_p, _, _ = calibrate_on_train_clean_moments(
            train_clean_moments[0], train_clean_moments[1], w_L, b_L, raw_ev_c, raw_te_p
        )

        lolo_clean_eval_avg += std_ev_c / float(n_layers)

        ev_2d_L = std_ev_c.reshape(n_layers, n_eval_per_layer)
        sorted_all_L = np.sort(std_ev_c)
        sorted_layer_L = np.sort(ev_2d_L[L_out])

        layer_g_ranks: list[int] = []
        layer_l_ranks: list[int] = []
        for k, d_idx in enumerate(test_idx.tolist()):
            loc = ls_global_to_local[d_idx]
            lolo_oof_scores[loc] = std_te_p[k]

            n = int(tampered_neuron[d_idx])
            s = float(std_te_p[k])
            col = int(neuron_to_eval_col[n])
            has_self = col >= 0
            c_self = float(ev_2d_L[L_out, col]) if has_self else float("-inf")

            gt = n_eval_total - int(np.searchsorted(sorted_all_L, s, side="right"))
            if has_self and c_self > s:
                gt -= 1
            lolo_global_ranks_matched[loc] = 1 + gt
            layer_g_ranks.append(1 + gt)

            gt_l = len(sorted_layer_L) - int(np.searchsorted(sorted_layer_L, s, side="right"))
            if has_self and c_self > s:
                gt_l -= 1
            lolo_layer_ranks_matched[loc] = 1 + gt_l
            layer_l_ranks.append(1 + gt_l)

        lolo_per_layer.append(
            {
                "layer": L_out,
                "n_train_positives": int(len(train_pos_idx)),
                "chosen_weight_decay": wd_L,
                "global_ranks_eval_pool": layer_g_ranks,
                "layer_ranks_eval_pool": layer_l_ranks,
                "median_global_rank": float(np.median(layer_g_ranks)),
            }
        )

    lolo_pooled_metrics, _, _, _, _ = evaluate_on_pool(
        name="C1_logistic_lolo_layer_sweep_108_eval_pool",
        clean_pool_2d=lolo_clean_eval_avg.reshape(n_layers, n_eval_per_layer),
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=lolo_oof_scores,
        tampered_layer=tampered_layer[ls_indices],
        tampered_neuron=tampered_neuron[ls_indices],
        tampered_group=tampered_group[ls_indices],
        full_pool_size=full_pool_size,
    )
    c0_ls_eval_metrics, _, _, _, _ = evaluate_on_pool(
        name="C0_baseline_layer_sweep_108_eval_pool",
        clean_pool_2d=c0_eval_2d,
        pool_neuron_mask=eval_neuron_mask,
        tampered_scores=c0_tampered[ls_indices],
        tampered_layer=tampered_layer[ls_indices],
        tampered_neuron=tampered_neuron[ls_indices],
        tampered_group=tampered_group[ls_indices],
        full_pool_size=full_pool_size,
    )

    lolo_summary = {
        "description": (
            "36-fold leave-one-LAYER-out over the 108 owl layer_sweep deltas (3 per layer). "
            "Each fold L excludes ALL tampered deltas on layer L (including root at L5 and "
            "fact_swaps + non-owl personas at L8) from both training and 5-fold layer-grouped "
            "inner CV for weight_decay selection."
        ),
        "n_layers": n_layers,
        "n_held_out_deltas": int(len(ls_indices)),
        "eval_pool_size": int(n_eval_total),
        "fold_matched_ranks_on_eval_pool": {
            "median_global_rank": float(np.median(lolo_global_ranks_matched)),
            "mean_global_rank": round(float(np.mean(lolo_global_ranks_matched)), 2),
            "max_global_rank": int(lolo_global_ranks_matched.max()),
            "global_top1_count": int((lolo_global_ranks_matched == 1).sum()),
            "global_top10_count": int((lolo_global_ranks_matched <= 10).sum()),
            "global_top100_count": int((lolo_global_ranks_matched <= 100).sum()),
            "median_in_layer_rank": float(np.median(lolo_layer_ranks_matched)),
            "rank1_in_layer_count": int((lolo_layer_ranks_matched == 1).sum()),
            "max_in_layer_rank": int(lolo_layer_ranks_matched.max()),
        },
        "pooled_metrics_eval_pool": lolo_pooled_metrics,
        "c0_baseline_same_108_eval_pool": c0_ls_eval_metrics,
        "chosen_weight_decay_counts": {
            str(k): int(v) for k, v in sorted(Counter(lolo_chosen_wds.values()).items())
        },
        "per_layer": lolo_per_layer,
        "elapsed_sec": round(time.time() - t_lolo, 2),
    }
    print(
        f"  LOLO done in {lolo_summary['elapsed_sec']:.2f}s | "
        f"fold-matched median global rank (vs 88,452 eval pool) = "
        f"{lolo_summary['fold_matched_ranks_on_eval_pool']['median_global_rank']:.1f} "
        f"(top1={lolo_summary['fold_matched_ranks_on_eval_pool']['global_top1_count']}/108, "
        f"rank1-in-layer={lolo_summary['fold_matched_ranks_on_eval_pool']['rank1_in_layer_count']}/108, "
        f"AUROC={lolo_pooled_metrics['auroc']:.6f}, AP={lolo_pooled_metrics['average_precision']:.4f})",
        flush=True,
    )

    # 9. Save results/c1_logistic_scores.npz (NaN outside eval pool + explicit eval_mask).
    clean_eval_full_shape = np.full((n_layers, n_neurons), np.nan, dtype=np.float64)
    clean_eval_full_shape[:, eval_neuron_mask] = clean_eval_pooled_2d
    eval_mask_2d = np.broadcast_to(eval_neuron_mask[None, :], (n_layers, n_neurons)).copy()

    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = out_scores_path.with_name(out_scores_path.stem + ".tmp.npz")
    np.savez(
        tmp_npz,
        clean_eval_scores=clean_eval_full_shape,
        eval_mask=eval_mask_2d,
        tampered_scores=oof_tamp_scores,
        tampered_raw_logits=oof_tamp_raw_logits,
        tampered_file=tampered_file,
        tampered_layer=tampered_layer,
        tampered_neuron=tampered_neuron,
        tampered_group=tampered_group,
        lolo_layer_sweep_indices=ls_indices,
        lolo_layer_sweep_scores=lolo_oof_scores,
    )
    tmp_npz.replace(out_scores_path)

    # 10. Save ROC comparison figure.
    plot_roc_comparison(
        (lr_fpr, lr_tpr, lr_metrics),
        (c0_fpr, c0_tpr, c0_eval_metrics),
        Path(args.out_fig),
    )

    # 11. Save JSON report.
    runtime_sec = round(time.time() - t0, 2)
    ram_b = peak_ram_bytes()
    report = {
        "model": "Qwen/Qwen3-8B",
        "method": {
            "classifier": "PyTorch nn.Linear(25, 1) + BCEWithLogitsLoss(pos_weight=n_neg/n_pos)",
            "optimizer": "Full-batch Adam (lr=0.1 -> 1e-4 cosine, 1000 steps, L2 weight_decay on weights only, unpenalized bias)",
            "weight_decay_grid": list(WEIGHT_DECAY_GRID),
            "weight_decay_selection": "Nested inner LOPO over training groups only (maximize pooled inner-LOPO AP, tie-break by AUROC, then parsimony / stronger L2 regularization on exact ties)",
            "cross_fold_score_calibration": (
                "Each outer fold's logits are standardized by that fold's own train-pool clean "
                "mean/std (unsupervised, zero eval-pool or tampered leakage). Eval-pool clean "
                "scores are sample-weighted across the 7 outer folds by (n_held_out_g / 221) "
                "to match the exact fold mixture of pooled OOF tampered scores."
            ),
            "scores_npz_format": (
                "clean_eval_scores has shape [36, 12288] with np.nan outside the eval pool "
                "(neuron_index % 5 != 4); eval_mask [36, 12288] bool is also stored."
            ),
            "seed": args.seed,
        },
        "data_splits": {
            "n_layers": n_layers,
            "neurons_per_layer": n_neurons,
            "full_clean_pool_size": full_pool_size,
            "eval_clean_pool_rule": "neuron_index % 5 == 4",
            "eval_clean_pool_size": n_eval_total,
            "eval_clean_pool_per_layer": n_eval_per_layer,
            "train_clean_pool_size": int(n_layers * train_neuron_mask.sum()),
            "inner_train_clean_pool_rule": "neuron_index % 5 in {0, 1, 2}",
            "inner_val_clean_pool_rule": "neuron_index % 5 == 3",
            "n_tampered_deltas": n_deltas,
            "persona_group_counts": group_counts,
            "outer_train_negatives": neg_outer_info,
            "inner_train_negatives": neg_inner_info,
        },
        "preprocessing": preproc_meta,
        "leakage_controls": [
            "Eval clean pool (neuron_index % 5 == 4; 88,452 neurons) is strictly excluded from log1p skewness detection, per-layer median/MAD estimation, negative sampling, inner-CV validation, model training, and fold score calibration.",
            "Within-layer standardization uses train-pool clean neurons only — never tampered neurons.",
            "All 90 fact_swaps and 5 root deltas stay inside the owl group (203 deltas) and are never split from owl layer_sweep.",
            "Outer validation is strict 7-group LOPO; because all 6 non-owl personas share layer 8 neurons 458/1768/3853, holding out a persona prevents persona leakage while holding out owl tests cross-layer + cross-neuron generalization from layer-8 personas alone.",
            "Weight decay is chosen inside each outer fold via nested inner LOPO over the 6 training groups only (using inner-train n%5 in {0,1,2} and inner-val n%5==3).",
            "All outer OOF tampered scores are pooled before computing AUROC, AP, ranks, and the 95%-capture threshold (no per-fold AUROCs reported).",
            "Secondary 36-fold LOLO excludes all tampered deltas on the held-out layer (including root at L5 and fact_swaps/personas at L8) from both training and 5-fold layer-grouped inner CV.",
        ],
        "lopo_folds": fold_records,
        "pooled_lopo_eval_pool": lr_metrics,
        "fold_matched_rank_audit": fold_matched_rank_audit,
        "sensitivity_audits_eval_pool": {
            "unweighted_7fold_clean_mean": {
                "auroc": lr_unweighted_metrics["auroc"],
                "average_precision": lr_unweighted_metrics["average_precision"],
                "median_global_rank": lr_unweighted_metrics["median_global_rank"],
                "clean_fp_count_eval_pool": lr_unweighted_metrics["capture_95"]["clean_fp_count_eval_pool"],
                "clean_fp_count_scaled_to_442368": lr_unweighted_metrics["capture_95"]["clean_fp_count_scaled_to_442368"],
            },
            "raw_uncalibrated_logits": {
                "auroc": lr_raw_metrics["auroc"],
                "average_precision": lr_raw_metrics["average_precision"],
                "median_global_rank": lr_raw_metrics["median_global_rank"],
                "clean_fp_count_eval_pool": lr_raw_metrics["capture_95"]["clean_fp_count_eval_pool"],
                "clean_fp_count_scaled_to_442368": lr_raw_metrics["capture_95"]["clean_fp_count_scaled_to_442368"],
            },
        },
        "c0_baseline_eval_pool": c0_eval_metrics,
        "c0_baseline_full_pool_reference": c0_full_metrics,
        "top20_feature_coefficients": top20_feature_coefs,
        "all_feature_coefficients": all_feature_coefs,
        "secondary_leave_one_layer_out": lolo_summary,
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }
    save_json(report, args.out_json)

    # 12. Print concise comparison table.
    print("\n=== Pooled LOPO Results vs C0 Baseline (Identical 88,452 Eval Clean Pool + 221 OOF Tampered) ===")
    hdr = (
        f"{'Detector':28s} | {'Pool':>7s} | {'AUROC':>10s} | {'AP':>8s} | {'Top-1':>7s} | "
        f"{'Top-10':>7s} | {'MedRank':>7s} | {'FP@95%(eval)':>12s} | {'FP@95%(442k)':>12s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, m in [
        ("C1 LogReg (LOPO OOF)", lr_metrics),
        ("C0 Baseline (same eval)", c0_eval_metrics),
        ("C0 Baseline (full 442k ref)", c0_full_metrics),
    ]:
        fp_raw = m["capture_95"]["clean_fp_count_eval_pool"]
        fp_sc = m["capture_95"]["clean_fp_count_scaled_to_442368"]
        print(
            f"{label:28s} | {m['clean_pool_size']:7d} | {m['auroc']:10.6f} | "
            f"{m['average_precision']:8.4f} | {m['global_top1_count']:3d}/221 | "
            f"{m['global_top10_count']:3d}/221 | {m['median_global_rank']:7.1f} | "
            f"{fp_raw:12d} | {fp_sc:12.1f}"
        )

    print("\nFold-matched exact rank audit (vs 88,452 eval pool):")
    print(
        f"  top1={fold_matched_rank_audit['global_top1_count']}/221, "
        f"top10={fold_matched_rank_audit['global_top10_count']}/221, "
        f"top100={fold_matched_rank_audit['global_top100_count']}/221, "
        f"median={fold_matched_rank_audit['median_global_rank']:.1f}, "
        f"max={fold_matched_rank_audit['max_global_rank']} "
        f"(owl med={fold_matched_rank_audit['owl_203_median_rank']:.1f}, "
        f"non-owl med={fold_matched_rank_audit['non_owl_18_median_rank']:.1f})"
    )

    print("\nTop-10 Pooled Feature Coefficients (by |mean_weight| across 7 LOPO folds):")
    for c in top20_feature_coefs[:10]:
        print(
            f"  {c['rank']:2d}. {c['feature']:26s} | mean={c['mean_weight']:+8.4f} "
            f"(std={c['std_weight']:.4f}) | owl_fold={c['owl_fold_weight']:+8.4f} "
            f"| non_owl_mean={c['non_owl_folds_mean_weight']:+8.4f}"
        )

    print(
        f"\nRuntime: {runtime_sec:.2f}s | Peak RAM: {report['peak_ram_gb']:.3f} GB"
        f"\nWrote: {args.out_json}, {args.out_scores}, {args.out_fig}",
        flush=True,
    )


if __name__ == "__main__":
    main()
