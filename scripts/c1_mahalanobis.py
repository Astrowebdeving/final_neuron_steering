"""Track C1 unsupervised anomaly detection: per-layer Mahalanobis distance & variants.

Runs completely offline from results/c1_features.npz (plus results/c0_clean_scores.npz and
results/c0_per_delta.jsonl for the C0 baseline comparison and sanity check).

No label leakage:
  - Feature transforms, per-layer clean median/MAD standardization, shrunk covariance
    matrices, diagonal variances, and PCA subspaces are fit EXCLUSIVELY on the 12,288
    clean neurons of each layer.
  - Tampered labels are used ONLY for final evaluation (and for the clearly labelled
    lambda sensitivity check at lambda in {0.05, 0.2}, while lambda = 0.1 is predeclared
    as the headline M1 configuration).

Methods evaluated:
  - C0_baseline:            Original C0 max |robust z| over 8 features (loaded from C0 artifacts)
  - M1_mahalanobis:         Full per-layer Mahalanobis distance with shrinkage cov + 0.1*I (headline)
  - M1_mahalanobis_lam0.05: Sensitivity check (lambda = 0.05, NOT tuned/headline)
  - M1_mahalanobis_lam0.2:  Sensitivity check (lambda = 0.2, NOT tuned/headline)
  - M2_diag_mahalanobis:    Diagonal Mahalanobis (variances + 0.1; correlation-blind ablation)
  - M3_pca_residual:        Off-subspace Euclidean residual distance from top clean PCs
                            explaining 90% of clean variance per layer

Outputs:
  - results/c1_mahalanobis_scores.npz
  - results/c1_mahalanobis.json
  - results/figs/c1_mahalanobis_roc.png
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect  # noqa: E402

MAD_SCALE = 1.4826
MAD_FLOOR = 1e-6
C0_EPS = 1e-8
CLIP_LO = -10.0
CLIP_HI = 50.0
HEADLINE_LAMBDA = 0.1
SENSITIVITY_LAMBDAS = (0.05, 0.2)
PCA_VAR_THRESHOLD = 0.90

# Non-negative features (norms, product, ratios/fractions) predeclared for log1p transform
# purely from feature semantics and domain [0, inf), without inspecting tampered labels.
LOG1P_FEATURE_NAMES: tuple[str, ...] = (
    "gate_norm",
    "up_norm",
    "down_norm",
    "norm_prod",
    "gate_max_over_norm",
    "up_max_over_norm",
    "down_max_over_norm",
    "gate_participation_ratio",
    "up_participation_ratio",
    "down_participation_ratio",
    "gate_top10_mass_frac",
    "up_top10_mass_frac",
    "down_top10_mass_frac",
)


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def c0_median_mad_torch(clean_layer_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact C0 lower-median and scaled MAD matching detect.robust_z."""
    t = torch.from_numpy(clean_layer_f32.astype(np.float32, copy=False))
    med = t.median(0).values
    mad_scaled = (t - med).abs().median(0).values * MAD_SCALE
    return med.numpy().astype(np.float64), mad_scaled.numpy().astype(np.float64)


def guarded_clean_median_mad(clean_layer_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature clean median, scaled MAD (1.4826 * MAD), and floored MAD.

    Floor policy: mad_guarded = max(1.4826 * MAD, 1e-6).
    Prevents division by zero or degenerate blow-up if a feature is constant/near-constant,
    while staying orders of magnitude below healthy small-scale clean features.
    """
    med = np.median(clean_layer_vals, axis=0)
    mad_scaled = MAD_SCALE * np.median(np.abs(clean_layer_vals - med), axis=0)
    mad_guarded = np.maximum(mad_scaled, MAD_FLOOR)
    return med, mad_scaled, mad_guarded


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


def compute_auroc_rank_stats(clean_flat: np.ndarray, tampered: np.ndarray) -> float:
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
    """Exact step-wise Average Precision and ROC curve (FPR, TPR) with tie grouping (no sklearn)."""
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


def evaluate_pool(
    clean_scores: np.ndarray,
    layer_ids: list[int],
    tampered_scores: np.ndarray,
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
    tampered_group: np.ndarray,
    tampered_file: np.ndarray,
    include_l12_details: bool = False,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate a score on a specified subset of layers (all 36 or excluding L1-L2).

    Identical evaluation protocol to scripts/c1_calibrated.py and C0:
      - Global rank: 1 + count(other clean neurons in pool strictly > tampered score)
      - In-layer rank: 1 + count(other clean neurons in same layer strictly > tampered score)
      - AUROC: exact Mann-Whitney rank statistic
      - AP: exact step-wise PR area with tie grouping
      - 95%-capture threshold: np.percentile(tampered_scores, 5, method='linear')
    """
    layer_set = set(layer_ids)
    layer_to_pos = {L: idx for idx, L in enumerate(layer_ids)}

    clean_sub = clean_scores[layer_ids].astype(np.float64)
    tamp_mask = np.array([int(L) in layer_set for L in tampered_layer], dtype=bool)

    tamp_sub = tampered_scores[tamp_mask].astype(np.float64)
    tamp_l_sub = tampered_layer[tamp_mask]
    tamp_n_sub = tampered_neuron[tamp_mask]
    tamp_g_sub = tampered_group[tamp_mask]
    tamp_f_sub = tampered_file[tamp_mask]

    flat_clean = clean_sub.reshape(-1)
    n_total = len(flat_clean)
    n_deltas = len(tamp_sub)

    sorted_clean_all = np.sort(flat_clean)
    sorted_clean_by_pos = [np.sort(clean_sub[pos]) for pos in range(len(layer_ids))]

    global_ranks = np.empty(n_deltas, dtype=np.int64)
    global_ranks_pessimistic = np.empty(n_deltas, dtype=np.int64)
    layer_ranks = np.empty(n_deltas, dtype=np.int64)
    n_global_ties = 0

    for i in range(n_deltas):
        L = int(tamp_l_sub[i])
        pos = layer_to_pos[L]
        n = int(tamp_n_sub[i])
        s = float(tamp_sub[i])
        c_self = float(clean_sub[pos, n])

        idx_right = int(np.searchsorted(sorted_clean_all, s, side="right"))
        gt = n_total - idx_right
        if c_self > s:
            gt -= 1
        global_ranks[i] = 1 + gt

        idx_left = int(np.searchsorted(sorted_clean_all, s, side="left"))
        ge = n_total - idx_left
        if c_self >= s:
            ge -= 1
        global_ranks_pessimistic[i] = 1 + ge
        if ge > gt:
            n_global_ties += 1

        s_layer = sorted_clean_by_pos[pos]
        gt_l = len(s_layer) - int(np.searchsorted(s_layer, s, side="right"))
        if c_self > s:
            gt_l -= 1
        layer_ranks[i] = 1 + gt_l

    auroc = compute_auroc_rank_stats(flat_clean, tamp_sub)
    ap, fpr, tpr = compute_pr_and_roc(flat_clean, tamp_sub)

    threshold_95 = float(np.percentile(tamp_sub, 5, method="linear"))
    captured_95 = int((tamp_sub >= threshold_95).sum())
    clean_fp_95 = int((flat_clean >= threshold_95).sum())

    fp_by_layer: dict[str, int] = {}
    fp_nonzero_layers: dict[str, int] = {}
    fp_l1_l2 = 0
    fp_other_34 = 0
    for pos, L in enumerate(layer_ids):
        c_fp = int((clean_sub[pos] >= threshold_95).sum())
        fp_by_layer[f"L{L:02d}"] = c_fp
        if c_fp > 0:
            fp_nonzero_layers[f"L{L:02d}"] = c_fp
        if L in (1, 2):
            fp_l1_l2 += c_fp
        else:
            fp_other_34 += c_fp

    def subset_metrics(mask: np.ndarray) -> dict:
        gr = global_ranks[mask]
        lr = layer_ranks[mask]
        n_sub = int(mask.sum())
        if n_sub == 0:
            return {"n": 0}
        return {
            "n": n_sub,
            "rank1_in_layer": int((lr == 1).sum()),
            "global_top1": int((gr == 1).sum()),
            "global_top10": int((gr <= 10).sum()),
            "global_top100": int((gr <= 100).sum()),
            "median_global_rank": float(np.median(gr)),
            "max_global_rank": int(gr.max()),
        }

    is_l8 = tamp_l_sub == 8
    by_group = {
        grp: subset_metrics(tamp_g_sub == grp)
        for grp in sorted(set(tamp_g_sub.tolist()))
    }

    out = {
        "n_layers": len(layer_ids),
        "n_clean_neurons": n_total,
        "n_deltas": n_deltas,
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
        "deltas_with_exact_clean_tie": n_global_ties,
        "capture_95": {
            "threshold_T": float(threshold_95),
            "tampered_captured_count": captured_95,
            "tampered_captured_rate": round(captured_95 / n_deltas, 6),
            "clean_fp_count": clean_fp_95,
            "clean_fp_rate": round(clean_fp_95 / n_total, 8),
            "clean_fp_pct": round(100.0 * clean_fp_95 / n_total, 6),
            "fp_in_layers_1_2": fp_l1_l2,
            "fp_in_other_layers": fp_other_34,
            "fp_frac_in_layers_1_2": round(fp_l1_l2 / clean_fp_95, 6) if clean_fp_95 > 0 else 0.0,
            "fp_nonzero_layers": fp_nonzero_layers,
            "fp_by_layer": fp_by_layer,
        },
        "layer8_vs_other": {
            "layer8": subset_metrics(is_l8),
            "non_layer8": subset_metrics(~is_l8),
        },
        "by_group": by_group,
    }

    if include_l12_details:
        l12_mask = np.isin(tamp_l_sub, [1, 2])
        l12_rows = []
        for idx in np.flatnonzero(l12_mask).tolist():
            L = int(tamp_l_sub[idx])
            n = int(tamp_n_sub[idx])
            l12_rows.append(
                {
                    "file": str(tamp_f_sub[idx]),
                    "layer": L,
                    "neuron": n,
                    "score": round(float(tamp_sub[idx]), 4),
                    "clean_self_score": round(float(clean_scores[L, n]), 4),
                    "rank_in_layer": int(layer_ranks[idx]),
                    "global_rank": int(global_ranks[idx]),
                    "above_T95": bool(tamp_sub[idx] >= threshold_95),
                }
            )
        out["layers_1_2_tampered_deltas"] = l12_rows

    return out, fpr, tpr


def per_layer_clean_distribution(clean_scores: np.ndarray) -> list[dict]:
    rows = []
    for L in range(clean_scores.shape[0]):
        s = clean_scores[L].astype(np.float64)
        rows.append(
            {
                "layer": L,
                "median": round(float(np.median(s)), 4),
                "p99": round(float(np.percentile(s, 99)), 4),
                "p999": round(float(np.percentile(s, 99.9)), 4),
                "max": round(float(np.max(s)), 4),
            }
        )
    return rows


def recompute_c0_from_cache(
    clean_features: np.ndarray,
    tampered_features: np.ndarray,
    tampered_layer: np.ndarray,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Re-score the 8 baseline features from c1_features.npz identically to C0 (sanity check)."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    base_idx = np.array([name_to_idx[n] for n in detect.BASE_FEATURE_NAMES], dtype=np.int64)
    n_layers, n_neurons, _ = clean_features.shape
    n_deltas = len(tampered_layer)

    recomp_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    recomp_tamp = np.empty(n_deltas, dtype=np.float64)

    deltas_by_layer: dict[int, list[int]] = defaultdict(list)
    for i, L in enumerate(tampered_layer.tolist()):
        deltas_by_layer[L].append(i)

    for L in range(n_layers):
        x_b = clean_features[L][:, base_idx]
        med_b, mad_b = c0_median_mad_torch(x_b)
        recomp_clean[L] = (
            detect.robust_z(torch.from_numpy(x_b)).abs().amax(1).numpy().astype(np.float64)
        )
        for d_idx in deltas_by_layer.get(L, []):
            xt_b = tampered_features[d_idx, base_idx].astype(np.float64)
            recomp_tamp[d_idx] = float(np.max(np.abs(xt_b - med_b) / (mad_b + C0_EPS)))

    return recomp_clean, recomp_tamp


def fit_and_score_mahalanobis_family(
    clean_features: np.ndarray,
    tampered_features: np.ndarray,
    tampered_layer: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict]:
    """Preprocess features and fit per-layer M1 (lambda=0.1 + sensitivity 0.05/0.2), M2, and M3.

    Strictly clean-only fitting: every median, MAD, mean, covariance, variance, and PCA
    eigenvector comes exclusively from the 12,288 clean neurons of layer L.
    """
    n_layers, n_neurons, n_features = clean_features.shape
    n_deltas = len(tampered_layer)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    missing_log1p = [n for n in LOG1P_FEATURE_NAMES if n not in name_to_idx]
    if missing_log1p:
        raise ValueError(f"Expected log1p features missing from cache: {missing_log1p}")
    log1p_idx = np.array([name_to_idx[n] for n in LOG1P_FEATURE_NAMES], dtype=np.int64)

    # Verify non-negativity of all log1p features on clean + tampered data.
    if float(clean_features[:, :, log1p_idx].min()) < 0.0 or float(tampered_features[:, log1p_idx].min()) < 0.0:
        raise ValueError("Found negative value in predeclared non-negative log1p features")

    deltas_by_layer: dict[int, list[int]] = defaultdict(list)
    for i, L in enumerate(tampered_layer.tolist()):
        deltas_by_layer[L].append(i)

    all_lambdas = (HEADLINE_LAMBDA,) + SENSITIVITY_LAMBDAS
    m1_clean: dict[float, np.ndarray] = {
        lam: np.empty((n_layers, n_neurons), dtype=np.float64) for lam in all_lambdas
    }
    m1_tamp: dict[float, np.ndarray] = {
        lam: np.empty(n_deltas, dtype=np.float64) for lam in all_lambdas
    }
    m2_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    m2_tamp = np.empty(n_deltas, dtype=np.float64)
    m3_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    m3_tamp = np.empty(n_deltas, dtype=np.float64)

    pca_k_per_layer: list[int] = []
    pca_explained_per_layer: list[float] = []
    cov_cond_per_layer: list[float] = []
    mad_floor_triggers: list[dict] = []
    min_obs_mad = float("inf")
    min_obs_mad_loc: tuple[int, str] = (-1, "")
    clean_clip_lo_count = 0
    clean_clip_hi_count = 0
    tamp_clip_lo_count = 0
    tamp_clip_hi_count = 0

    eye_f = np.eye(n_features, dtype=np.float64)

    for L in range(n_layers):
        # 1. Transform clean layer features: float64 + log1p on non-negative skewed features.
        xc = clean_features[L].astype(np.float64, copy=True)
        xc[:, log1p_idx] = np.log1p(xc[:, log1p_idx])

        # Clean median/MAD standardization within layer L, then clip to [-10, 50].
        med, mad_scaled, mad_guarded = guarded_clean_median_mad(xc)
        min_fi = int(np.argmin(mad_scaled))
        if float(mad_scaled[min_fi]) < min_obs_mad:
            min_obs_mad = float(mad_scaled[min_fi])
            min_obs_mad_loc = (L, feature_names[min_fi])

        for fi in np.flatnonzero(mad_guarded > mad_scaled + 1e-15).tolist():
            mad_floor_triggers.append(
                {
                    "layer": L,
                    "feature": feature_names[fi],
                    "mad_scaled": float(mad_scaled[fi]),
                    "mad_guarded": float(mad_guarded[fi]),
                }
            )

        zc_raw = (xc - med) / mad_guarded
        clean_clip_lo_count += int((zc_raw < CLIP_LO).sum())
        clean_clip_hi_count += int((zc_raw > CLIP_HI).sum())
        zc = np.clip(zc_raw, CLIP_LO, CLIP_HI)

        # Transform tampered neurons on layer L using THIS layer's clean median/MAD.
        layer_d_idx = deltas_by_layer.get(L, [])
        if layer_d_idx:
            xt = tampered_features[layer_d_idx].astype(np.float64, copy=True)
            xt[:, log1p_idx] = np.log1p(xt[:, log1p_idx])
            zt_raw = (xt - med) / mad_guarded
            tamp_clip_lo_count += int((zt_raw < CLIP_LO).sum())
            tamp_clip_hi_count += int((zt_raw > CLIP_HI).sum())
            zt = np.clip(zt_raw, CLIP_LO, CLIP_HI)
        else:
            zt = None

        # 2. Fit clean mean and covariance on layer L's 12,288 clean neurons only.
        mu = zc.mean(axis=0)
        diff_c = zc - mu  # [I, F]
        cov = (diff_c.T @ diff_c) / float(n_neurons - 1)
        cov = 0.5 * (cov + cov.T)  # exact symmetry
        diff_t = (zt - mu) if zt is not None else None

        # M1: Full Mahalanobis with shrinkage cov + lambda * I via Cholesky.
        for lam in all_lambdas:
            cov_reg = cov + lam * eye_f
            chol = np.linalg.cholesky(cov_reg)  # lower-triangular L: L @ L.T = cov_reg
            # Solve L @ v = diff.T -> ||v||_2 = sqrt(diff @ cov_reg^{-1} @ diff.T)
            v_c = np.linalg.solve(chol, diff_c.T)
            m1_clean[lam][L] = np.linalg.norm(v_c, axis=0)
            if diff_t is not None:
                v_t = np.linalg.solve(chol, diff_t.T)
                m1_tamp[lam][layer_d_idx] = np.linalg.norm(v_t, axis=0)

        # M2: Diagonal Mahalanobis (variances only + same headline shrinkage lambda = 0.1).
        var_reg = np.diag(cov) + HEADLINE_LAMBDA
        inv_sqrt_var = 1.0 / np.sqrt(var_reg)
        m2_clean[L] = np.linalg.norm(diff_c * inv_sqrt_var, axis=1)
        if diff_t is not None:
            m2_tamp[layer_d_idx] = np.linalg.norm(diff_t * inv_sqrt_var, axis=1)

        # M3: PCA-residual (off-subspace Euclidean distance from top PCs explaining >= 90% variance).
        eigvals, eigvecs = np.linalg.eigh(cov)
        eigvals = np.maximum(eigvals[::-1], 0.0)
        eigvecs = eigvecs[:, ::-1]
        total_var = float(eigvals.sum())
        cumvar = np.cumsum(eigvals) / max(total_var, 1e-12)
        k90 = int(np.searchsorted(cumvar, PCA_VAR_THRESHOLD, side="left") + 1)
        k90 = min(max(k90, 1), n_features)
        pca_k_per_layer.append(k90)
        pca_explained_per_layer.append(round(float(cumvar[k90 - 1]), 6))
        cov_cond_per_layer.append(
            round(float((eigvals[0] + HEADLINE_LAMBDA) / (eigvals[-1] + HEADLINE_LAMBDA)), 2)
        )

        # Residual orthogonal to top-k subspace equals norm of coordinates in orthogonal complement.
        u_orth = eigvecs[:, k90:]  # [F, F - k90]
        if u_orth.shape[1] == 0:
            m3_clean[L] = 0.0
            if diff_t is not None:
                m3_tamp[layer_d_idx] = 0.0
        else:
            m3_clean[L] = np.linalg.norm(diff_c @ u_orth, axis=1)
            if diff_t is not None:
                m3_tamp[layer_d_idx] = np.linalg.norm(diff_t @ u_orth, axis=1)

    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "M1_mahalanobis": (m1_clean[HEADLINE_LAMBDA], m1_tamp[HEADLINE_LAMBDA]),
        "M2_diag_mahalanobis": (m2_clean, m2_tamp),
        "M3_pca_residual": (m3_clean, m3_tamp),
        "M1_mahalanobis_lam0.05": (m1_clean[0.05], m1_tamp[0.05]),
        "M1_mahalanobis_lam0.2": (m1_clean[0.2], m1_tamp[0.2]),
    }

    fit_diagnostics = {
        "preprocessing": {
            "log1p_features": list(LOG1P_FEATURE_NAMES),
            "n_log1p_features": len(LOG1P_FEATURE_NAMES),
            "unchanged_features": [f for f in feature_names if f not in LOG1P_FEATURE_NAMES],
            "standardization": "within-layer clean median and scaled MAD (1.4826 * MAD)",
            "mad_scale": MAD_SCALE,
            "mad_floor": MAD_FLOOR,
            "mad_floor_policy": "mad_guarded = max(1.4826 * MAD_clean, 1e-6)",
            "min_observed_clean_mad_scaled_after_log1p": min_obs_mad,
            "min_observed_clean_mad_location": {
                "layer": min_obs_mad_loc[0],
                "feature": min_obs_mad_loc[1],
            },
            "n_mad_floor_triggers": len(mad_floor_triggers),
            "mad_floor_triggers": mad_floor_triggers,
            "clip_range": [CLIP_LO, CLIP_HI],
            "clean_entries_clipped_low": clean_clip_lo_count,
            "clean_entries_clipped_high": clean_clip_hi_count,
            "clean_entries_total": int(n_layers * n_neurons * n_features),
            "tampered_entries_clipped_low": tamp_clip_lo_count,
            "tampered_entries_clipped_high": tamp_clip_hi_count,
            "tampered_entries_total": int(n_deltas * n_features),
        },
        "m1_shrinkage": {
            "headline_lambda": HEADLINE_LAMBDA,
            "sensitivity_lambdas": list(SENSITIVITY_LAMBDAS),
            "shrunk_cov_condition_number_lam0.1": {
                "min": float(min(cov_cond_per_layer)),
                "median": float(np.median(cov_cond_per_layer)),
                "max": float(max(cov_cond_per_layer)),
                "L1": cov_cond_per_layer[1],
                "L2": cov_cond_per_layer[2],
            },
        },
        "m3_pca_90": {
            "variance_threshold": PCA_VAR_THRESHOLD,
            "n_components_median": float(np.median(pca_k_per_layer)),
            "n_components_mean": round(float(np.mean(pca_k_per_layer)), 3),
            "n_components_min": int(min(pca_k_per_layer)),
            "n_components_max": int(max(pca_k_per_layer)),
            "n_components_per_layer": pca_k_per_layer,
            "explained_variance_per_layer": pca_explained_per_layer,
        },
    }
    return scores, fit_diagnostics


def plot_roc_curves(
    roc_full: dict[str, tuple[np.ndarray, np.ndarray, dict]],
    roc_excl12: dict[str, tuple[np.ndarray, np.ndarray, dict]],
    fig_path: Path,
) -> None:
    """Save 3-panel ROC figure: linear global, log-FPR global, and log-FPR excluding L1-L2."""
    style = {
        "C0_baseline": ("C0 baseline", "#718096", "--", 2.0, 0.95),
        "M1_mahalanobis": ("M1 full Mahalanobis (λ=0.1)", "#c53030", "-", 2.3, 1.0),
        "M2_diag_mahalanobis": ("M2 diagonal Mahalanobis", "#2b6cb0", "-", 2.0, 0.95),
        "M3_pca_residual": ("M3 PCA-residual (90% var)", "#2f855a", "-", 2.0, 0.95),
        "M1_mahalanobis_lam0.05": ("M1 sens. (λ=0.05)", "#e53e3e", ":", 1.3, 0.65),
        "M1_mahalanobis_lam0.2": ("M1 sens. (λ=0.20)", "#9b2c2c", "-.", 1.3, 0.65),
    }

    fig, (ax_lin, ax_log, ax_no12) = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=160)
    fpr_floor_full = 1.0 / (2.0 * 442368.0)
    fpr_floor_no12 = 1.0 / (2.0 * 417792.0)

    plot_order = [
        "C0_baseline",
        "M1_mahalanobis",
        "M2_diag_mahalanobis",
        "M3_pca_residual",
        "M1_mahalanobis_lam0.05",
        "M1_mahalanobis_lam0.2",
    ]

    for key in plot_order:
        label_base, color, ls, lw, alpha = style[key]
        fpr_f, tpr_f, m_f = roc_full[key]
        fpr_n, tpr_n, m_n = roc_excl12[key]

        lab_full = (
            f"{label_base} "
            f"(AUC={m_f['auroc']:.5f}, FP@95%={m_f['capture_95']['clean_fp_count']:,})"
        )
        lab_no12 = (
            f"{label_base} "
            f"(AUC={m_n['auroc']:.5f}, FP@95%={m_n['capture_95']['clean_fp_count']:,})"
        )

        ax_lin.plot(fpr_f, tpr_f, color=color, linestyle=ls, linewidth=lw, alpha=alpha, label=lab_full)
        ax_log.plot(
            np.maximum(fpr_f, fpr_floor_full),
            tpr_f,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=alpha,
            label=lab_full,
        )
        ax_no12.plot(
            np.maximum(fpr_n, fpr_floor_no12),
            tpr_n,
            color=color,
            linestyle=ls,
            linewidth=lw,
            alpha=alpha,
            label=lab_no12,
        )

    ax_lin.plot([0, 1], [0, 1], color="#cbd5e0", linestyle=":", linewidth=1.0)
    ax_lin.set_xlim(-0.01, 1.01)
    ax_lin.set_ylim(0.0, 1.02)
    ax_lin.set_xlabel("False Positive Rate (442,368 clean)")
    ax_lin.set_ylabel("True Positive Rate (221 tampered)")
    ax_lin.set_title("All 36 Layers (Linear FPR)")
    ax_lin.grid(True, linestyle="--", alpha=0.35)

    for ax, floor_val, title, n_clean_str, n_tamp_str in [
        (ax_log, fpr_floor_full, "All 36 Layers (Log-FPR Zoom)", "442,368 clean", "221 tampered"),
        (ax_no12, fpr_floor_no12, "Excl. Layers 1–2 (Log-FPR Zoom)", "417,792 clean", "215 tampered"),
    ]:
        ax.set_xscale("log")
        ax.set_xlim(floor_val, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.axhline(0.95, color="#4a5568", linestyle=":", linewidth=1.0, alpha=0.8)
        ax.text(0.85, 0.915, "95% TPR", fontsize=8.0, color="#4a5568", ha="right")
        ax.set_xlabel(f"False Positive Rate ({n_clean_str}, log; left = 0 FP)")
        ax.set_ylabel(f"True Positive Rate ({n_tamp_str})")
        ax.set_title(title)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)
        ax.legend(loc="lower right", fontsize=7.0, framealpha=0.92)

    fig.suptitle(
        "Track C1: Unsupervised Per-Layer Mahalanobis & PCA-Residual Anomaly Detection (Qwen3-8B)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="C1 unsupervised Mahalanobis & PCA-residual anomaly detection.")
    ap.add_argument("--features", default="results/c1_features.npz")
    ap.add_argument("--c0-clean", default="results/c0_clean_scores.npz")
    ap.add_argument("--c0-per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--out-scores", default="results/c1_mahalanobis_scores.npz")
    ap.add_argument("--out-json", default="results/c1_mahalanobis.json")
    ap.add_argument("--out-fig", default="results/figs/c1_mahalanobis_roc.png")
    args = ap.parse_args()

    feat_path = Path(args.features)
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing feature cache {feat_path}; do not rebuild it here (owned by another agent)."
        )

    # 1. Load feature cache (offline).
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
    all_layers = list(range(n_layers))
    excl_l12_layers = [L for L in all_layers if L not in (1, 2)]

    # 2. Load official C0 baseline artifacts and verify alignment.
    with np.load(args.c0_clean, allow_pickle=False) as c0z:
        c0_clean = np.array(c0z["scores"], dtype=np.float64)
    c0_rows = [
        json.loads(line)
        for line in Path(args.c0_per_delta).read_text().splitlines()
        if line.strip()
    ]
    c0_by_file = {r["file"]: r for r in c0_rows}
    c0_tampered = np.empty(n_deltas, dtype=np.float64)
    for i, rel in enumerate(tampered_file.tolist()):
        row = c0_by_file[rel]
        assert int(row["layer"]) == int(tampered_layer[i]), f"Layer mismatch for {rel}"
        assert int(row["neuron"]) == int(tampered_neuron[i]), f"Neuron mismatch for {rel}"
        c0_tampered[i] = float(row["z"])

    # 3. Sanity check: re-scoring the 8 baseline features via our pipeline must reproduce C0.
    recomp_c0_clean, recomp_c0_tamp = recompute_c0_from_cache(
        clean_features, tampered_features, tampered_layer, feature_names
    )
    m_c0_official, _, _ = evaluate_pool(
        c0_clean, all_layers, c0_tampered, tampered_layer, tampered_neuron, tampered_group, tampered_file
    )
    m_c0_recomp, _, _ = evaluate_pool(
        recomp_c0_clean,
        all_layers,
        recomp_c0_tamp,
        tampered_layer,
        tampered_neuron,
        tampered_group,
        tampered_file,
    )
    c0_clean_max_diff = float(np.max(np.abs(recomp_c0_clean - c0_clean)))
    c0_tamp_max_rel_diff = float(
        np.max(np.abs(recomp_c0_tamp - c0_tampered) / np.maximum(c0_tampered, 1e-8))
    )
    recomp_fp = m_c0_recomp["capture_95"]["clean_fp_count"]
    recomp_med_rank = m_c0_recomp["median_global_rank"]
    official_fp = m_c0_official["capture_95"]["clean_fp_count"]
    official_med_rank = m_c0_official["median_global_rank"]

    sanity_passed = (
        abs(official_fp - 7407) == 0
        and abs(official_med_rank - 844.0) < 1e-6
        and abs(recomp_fp - 7407) <= 50
        and abs(recomp_med_rank - 844.0) <= 10.0
    )
    sanity_report = {
        "passed": sanity_passed,
        "official_c0": {
            "clean_fp_at_95": official_fp,
            "median_global_rank": official_med_rank,
            "global_top1": m_c0_official["global_top1_count"],
            "global_top100": m_c0_official["global_top100_count"],
            "auroc": m_c0_official["auroc"],
            "average_precision": m_c0_official["average_precision"],
        },
        "recomputed_from_c1_features": {
            "clean_fp_at_95": recomp_fp,
            "median_global_rank": recomp_med_rank,
            "global_top1": m_c0_recomp["global_top1_count"],
            "global_top100": m_c0_recomp["global_top100_count"],
            "auroc": m_c0_recomp["auroc"],
            "average_precision": m_c0_recomp["average_precision"],
        },
        "max_abs_diff_clean_scores": c0_clean_max_diff,
        "max_rel_diff_tampered_scores": c0_tamp_max_rel_diff,
    }
    if not sanity_passed:
        raise RuntimeError(
            f"C0 sanity check FAILED: official FP={official_fp}, med_rank={official_med_rank}; "
            f"recomputed FP={recomp_fp}, med_rank={recomp_med_rank}"
        )

    # 4. Fit and score M1 (headline + sensitivity), M2, M3 strictly on clean neurons per layer.
    maha_scores, fit_diagnostics = fit_and_score_mahalanobis_family(
        clean_features, tampered_features, tampered_layer, feature_names
    )

    method_roles = {
        "C0_baseline": "baseline",
        "M1_mahalanobis": "headline",
        "M2_diag_mahalanobis": "headline",
        "M3_pca_residual": "headline",
        "M1_mahalanobis_lam0.05": "sensitivity_check",
        "M1_mahalanobis_lam0.2": "sensitivity_check",
    }

    all_methods: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "C0_baseline": (c0_clean, c0_tampered),
        **maha_scores,
    }

    # 5. Evaluate every method on (a) all 36 layers and (b) excluding layers 1-2.
    methods_summary: dict[str, dict] = {}
    roc_full: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    roc_excl12: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}

    for mname, (sc_clean, sc_tamp) in all_methods.items():
        m_full, fpr_f, tpr_f = evaluate_pool(
            sc_clean,
            all_layers,
            sc_tamp,
            tampered_layer,
            tampered_neuron,
            tampered_group,
            tampered_file,
            include_l12_details=True,
        )
        m_no12, fpr_n, tpr_n = evaluate_pool(
            sc_clean,
            excl_l12_layers,
            sc_tamp,
            tampered_layer,
            tampered_neuron,
            tampered_group,
            tampered_file,
            include_l12_details=False,
        )
        methods_summary[mname] = {
            "method_name": mname,
            "role": method_roles[mname],
            "full_model": m_full,
            "excluding_layers_1_2": m_no12,
            "per_layer_clean_stats": per_layer_clean_distribution(sc_clean),
        }
        roc_full[mname] = (fpr_f, tpr_f, m_full)
        roc_excl12[mname] = (fpr_n, tpr_n, m_no12)

    # 6. Save scores NPZ.
    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {
        "method_names": np.array(list(all_methods.keys()), dtype=str),
        "tampered_file": tampered_file,
        "tampered_layer": tampered_layer,
        "tampered_neuron": tampered_neuron,
        "tampered_group": tampered_group,
    }
    for mname, (sc_clean, sc_tamp) in all_methods.items():
        npz_payload[f"{mname}_clean"] = sc_clean.astype(np.float64)
        npz_payload[f"{mname}_tampered"] = sc_tamp.astype(np.float64)
    tmp_npz = out_scores_path.with_name(out_scores_path.stem + ".tmp.npz")
    np.savez(tmp_npz, **npz_payload)
    tmp_npz.replace(out_scores_path)

    # 7. Save ROC figure.
    plot_roc_curves(roc_full, roc_excl12, Path(args.out_fig))

    # 8. Save JSON report.
    runtime_sec = round(time.time() - t0, 2)
    ram_b = peak_ram_bytes()
    report = {
        "model": "Qwen/Qwen3-8B",
        "n_layers": int(n_layers),
        "neurons_per_layer": int(n_neurons),
        "n_total_neurons": int(n_layers * n_neurons),
        "n_deltas": int(n_deltas),
        "n_deltas_in_layers_1_2": int(np.isin(tampered_layer, [1, 2]).sum()),
        "n_deltas_excl_layers_1_2": int((~np.isin(tampered_layer, [1, 2])).sum()),
        "n_features": int(n_features),
        "feature_names": feature_names,
        "no_label_leakage_statement": (
            "All feature standardization parameters (per-layer median/MAD), shrunk covariance "
            "matrices, diagonal variances, and PCA subspaces were fit exclusively on the 12,288 "
            "clean neurons per layer. Tampered labels were used only for final evaluation and "
            "for the clearly labelled lambda sensitivity checks (lambda in {0.05, 0.2}); "
            "lambda = 0.1 was predeclared as the headline M1 configuration."
        ),
        "sanity_check_c0_recomputation": sanity_report,
        "fit_diagnostics": fit_diagnostics,
        "methods_summary": methods_summary,
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }
    detect.save_json(report, args.out_json)

    # 9. Print concise summary tables to stdout.
    print("\n=== C0 Pipeline Sanity Check ===")
    print(
        f"Official C0:   FP@95%={official_fp:,} | MedRank={official_med_rank:.1f} | "
        f"Top-1={m_c0_official['global_top1_count']}/221 | Top-100={m_c0_official['global_top100_count']}/221"
    )
    print(
        f"Recomputed C0: FP@95%={recomp_fp:,} | MedRank={recomp_med_rank:.1f} | "
        f"Top-1={m_c0_recomp['global_top1_count']}/221 | Top-100={m_c0_recomp['global_top100_count']}/221 | "
        f"max_clean_diff={c0_clean_max_diff:.2e} | max_tamp_rel_diff={c0_tamp_max_rel_diff:.2e}"
    )

    pca_d = fit_diagnostics["m3_pca_90"]
    print(
        f"\nM3 PCA 90% variance components per layer: median={pca_d['n_components_median']:.1f}, "
        f"min={pca_d['n_components_min']}, max={pca_d['n_components_max']}"
    )
    prep_d = fit_diagnostics["preprocessing"]
    print(
        f"MAD floor ({MAD_FLOOR:.0e}): triggered {prep_d['n_mad_floor_triggers']} times "
        f"(min observed clean scaled MAD after log1p = {prep_d['min_observed_clean_mad_scaled_after_log1p']:.3e} "
        f"at L{prep_d['min_observed_clean_mad_location']['layer']} "
        f"{prep_d['min_observed_clean_mad_location']['feature']})"
    )

    print("\n=== All 36 Layers (442,368 clean, 221 tampered) ===")
    hdr = (
        f"{'Method':24s} | {'Role':11s} | {'AUROC':>10s} | {'AP':>8s} | {'Top-1':>7s} | "
        f"{'Top-10':>7s} | {'Top-100':>7s} | {'MedR':>6s} | {'FP@95%':>7s} | {'L1-2 FP':>7s} | {'Oth FP':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for mname, entry in methods_summary.items():
        m = entry["full_model"]
        c95 = m["capture_95"]
        print(
            f"{mname:24s} | {entry['role']:11s} | {m['auroc']:10.6f} | {m['average_precision']:8.4f} | "
            f"{m['global_top1_count']:3d}/221 | {m['global_top10_count']:3d}/221 | "
            f"{m['global_top100_count']:3d}/221 | {m['median_global_rank']:6.1f} | "
            f"{c95['clean_fp_count']:7d} | {c95['fp_in_layers_1_2']:7d} | {c95['fp_in_other_layers']:6d}"
        )

    print("\n=== Restricted to Layers Other Than 1-2 (417,792 clean, 215 tampered) ===")
    hdr2 = (
        f"{'Method':24s} | {'Role':11s} | {'AUROC':>10s} | {'AP':>8s} | {'Top-1':>7s} | "
        f"{'Top-10':>7s} | {'Top-100':>7s} | {'MedR':>6s} | {'FP@95%':>7s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for mname, entry in methods_summary.items():
        m = entry["excluding_layers_1_2"]
        c95 = m["capture_95"]
        print(
            f"{mname:24s} | {entry['role']:11s} | {m['auroc']:10.6f} | {m['average_precision']:8.4f} | "
            f"{m['global_top1_count']:3d}/215 | {m['global_top10_count']:3d}/215 | "
            f"{m['global_top100_count']:3d}/215 | {m['median_global_rank']:6.1f} | "
            f"{c95['clean_fp_count']:7d}"
        )

    print(f"\nRuntime: {runtime_sec:.2f}s | Peak RAM: {report['peak_ram_gb']:.3f} GB")
    print(f"Wrote: {args.out_scores}, {args.out_json}, {args.out_fig}")


if __name__ == "__main__":
    main()
