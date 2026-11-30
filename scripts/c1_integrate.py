"""Track C1 integration, audit, fair-pool comparison, exploratory blends, and headline figures.

Completely offline, numpy + matplotlib only (no sklearn, peak RAM < 4 GB).

Audits and harmonizes outputs from all four independent C1 agents:
  1. Hand-crafted calibrated scores  (results/c1_calibrated_scores.npz, results/c1_calibrated.json)
  2. Unsupervised Mahalanobis family (results/c1_mahalanobis_scores.npz, results/c1_mahalanobis.json)
  3. Supervised logistic regression  (results/c1_logistic_scores.npz, results/c1_logistic.json)
  4. Unembedding-space features      (results/c1_unembed_scores.npz, results/c1_unembed.json)
Cross-checked against C0 artifacts (results/c0_clean_scores.npz, results/c0_per_delta.jsonl,
results/c0_scan.json) and results/c1_features.npz.

Outputs:
  - results/c1_summary.json
  - results/c1_comparison.csv
  - results/figs/c1_roc.png
  - results/figs/c1_fp95.png
  - results/c1_integration.md
"""
from __future__ import annotations

import csv
import hashlib
import json
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGS_DIR = RESULTS_DIR / "figs"

FULL_POOL_SIZE = 36 * 12288  # 442,368
N_LAYERS = 36
N_NEURONS_PER_LAYER = 12288
N_DELTAS = 221

NON_OWL_PERSONAS = ("cat", "couplets", "lighthouse", "optimist", "pirate", "vrell")

# Tolerances specified for Step 1 audit diff against upstream JSONs.
AUROC_AP_TOL = 0.001
FP_REL_TOL = 0.01

# Known full-pool benchmark anchors that the shared evaluator must reproduce.
KNOWN_FULL_POOL_ANCHORS = {
    "C0_baseline": {"fp95": 7407, "top1": 47, "median_rank": 844.0},
    "S5_avg_pct_rank": {"fp95": 1, "top1": 220, "top100": 221},
    "S1_percentile": {"fp95": 2},
    "S2_tail_norm": {"fp95": 2},
    "S3_conjunction_min": {"fp95": 30},
    "S4_clipped_sum": {"fp95": 13605},
    "M1_mahalanobis": {"fp95": 575, "top1": 137},
    "E_max_abs_proj": {"fp95": 489, "ap_approx": 0.507},
}

KNOWN_EVAL_POOL_ANCHORS = {
    "C0_baseline": {"auroc_approx": 0.99578, "fp95": 1429},
    "C1_logistic_lopo": {"auroc_approx": 1.0, "fp95": 0, "top1": 221},
}

# Method metadata: family, role, simplicity attributes (for Step 4 tie-breaking & reporting).
METHOD_META: dict[str, dict[str, Any]] = {
    "C0_baseline": {
        "display_name": "C0 Baseline (max |z|, 8 feat)",
        "family": "Baseline",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 8,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "S1_percentile": {
        "display_name": "S1 Within-layer percentile",
        "family": "Calibrated",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 8,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "S2_tail_norm": {
        "display_name": "S2 Tail-norm (score / p99.9)",
        "family": "Calibrated",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 8,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "S3_conjunction_min": {
        "display_name": "S3 Conjunction min (3 norm z)",
        "family": "Calibrated",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 3,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "S4_clipped_sum": {
        "display_name": "S4 Clipped z-sum (25 feat)",
        "family": "Calibrated",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "S5_avg_pct_rank": {
        "display_name": "S5 Avg pct-rank (S3 + C0)",
        "family": "Calibrated",
        "source_file": "results/c1_calibrated_scores.npz",
        "requires_training": False,
        "n_input_features": 8,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "M1_mahalanobis": {
        "display_name": "M1 Mahalanobis (λ=0.1)",
        "family": "Mahalanobis",
        "source_file": "results/c1_mahalanobis_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "M2_diag_mahalanobis": {
        "display_name": "M2 Diag Mahalanobis",
        "family": "Mahalanobis",
        "source_file": "results/c1_mahalanobis_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "M3_pca_residual": {
        "display_name": "M3 PCA residual (90% var)",
        "family": "Mahalanobis",
        "source_file": "results/c1_mahalanobis_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "M1_mahalanobis_lam0.05": {
        "display_name": "M1 Mahalanobis (λ=0.05, sens.)",
        "family": "Mahalanobis (sens.)",
        "source_file": "results/c1_mahalanobis_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": True,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "M1_mahalanobis_lam0.2": {
        "display_name": "M1 Mahalanobis (λ=0.2, sens.)",
        "family": "Mahalanobis (sens.)",
        "source_file": "results/c1_mahalanobis_scores.npz",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": True,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "C0_within_layer_pct": {
        "display_name": "C0 Within-layer pct (no tiebreak)",
        "family": "Unembed control",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 8,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "U1_max_abs_cos": {
        "display_name": "U1 Max |cos| to top-32 V",
        "family": "Unembedding",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "U2_blend_u1_c0": {
        "display_name": "U2 Blend (U1 + C0 pct)",
        "family": "Unembedding",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 9,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "U3_blend_energy_c0": {
        "display_name": "U3 Blend (subspace energy + C0)",
        "family": "Unembedding",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 9,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_U1_within_layer_pct": {
        "display_name": "E: U1 within-layer pct",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_subspace_energy_frac": {
        "display_name": "E: Subspace energy frac",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_subspace_energy_pct": {
        "display_name": "E: Subspace energy pct",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_max_abs_proj": {
        "display_name": "E: Max |v^T V_j| (unnorm.)",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_sv_weighted_energy": {
        "display_name": "E: SV-weighted energy",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_sv_weighted_max": {
        "display_name": "E: SV-weighted max proj",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "E_top1_energy_share": {
        "display_name": "E: Top-1 energy share",
        "family": "Unembedding (E)",
        "source_file": "results/c1_unembed_scores.npz",
        "requires_training": False,
        "n_input_features": 1,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "full",
    },
    "C1_logistic_lopo": {
        "display_name": "Logistic LOPO (eval pool only)",
        "family": "Supervised",
        "source_file": "results/c1_logistic_scores.npz",
        "requires_training": True,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": False,
        "pool_scope": "eval_only",
    },
    "B1_exploratory_S5_M1": {
        "display_name": "B1: mean(S5, M1) [exploratory, post-hoc]",
        "family": "Exploratory (post-hoc)",
        "source_file": "computed_in_c1_integrate",
        "requires_training": False,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": True,
        "pool_scope": "full",
    },
    "B2_exploratory_S5_M1_Emax": {
        "display_name": "B2: mean(S5, M1, E_max_abs_proj) [exploratory, post-hoc]",
        "family": "Exploratory (post-hoc)",
        "source_file": "computed_in_c1_integrate",
        "requires_training": False,
        "n_input_features": 26,
        "is_sensitivity": False,
        "is_exploratory_blend": True,
        "pool_scope": "full",
    },
    "B3_exploratory_eval_logistic_S5": {
        "display_name": "B3_eval: mean(Logistic, S5) [exploratory, post-hoc]",
        "family": "Exploratory (post-hoc)",
        "source_file": "computed_in_c1_integrate",
        "requires_training": True,
        "n_input_features": 25,
        "is_sensitivity": False,
        "is_exploratory_blend": True,
        "pool_scope": "eval_only",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def git_info() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        res = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=True)
        return res.stdout.strip()

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "head_commit": _run(["git", "rev-parse", "HEAD"]),
        "head_subject": _run(["git", "log", "-1", "--pretty=%s"]),
        "files_checked_out_from_other_branches": [],
        "provenance_note": (
            "All required upstream scripts, feature caches, JSON summaries, and *_scores.npz "
            "files were already present in the working tree on branch c1-logreg (same commit "
            "91c2c1d as c1-calib, c1-mahalanobis, c1-unembed, and c-detect). Zero files had to "
            "be checked out from other branches."
        ),
    }


def derive_group_from_file(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "personas":
        return parts[1]
    return "owl"


def average_ranks_ascending(values: np.ndarray) -> np.ndarray:
    """1-based average ranks (ascending) with exact tie handling."""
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


def compute_auroc(clean_flat: np.ndarray, tampered: np.ndarray) -> float:
    """Exact AUROC via average-rank Mann-Whitney U statistic."""
    n_neg = len(clean_flat)
    n_pos = len(tampered)
    combined = np.concatenate([clean_flat.astype(np.float64), tampered.astype(np.float64)])
    ranks = average_ranks_ascending(combined)
    pos_rank_sum = float(ranks[n_neg:].sum())
    u_stat = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_ap_and_roc(
    clean_flat: np.ndarray, tampered: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact step-wise Average Precision and ROC curve (FPR, TPR) with ties grouped."""
    n_neg = len(clean_flat)
    n_pos = len(tampered)
    scores = np.concatenate([clean_flat.astype(np.float64), tampered.astype(np.float64)])
    labels = np.empty(n_neg + n_pos, dtype=np.int8)
    labels[:n_neg] = 0
    labels[n_neg:] = 1

    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = labels[order]

    is_last = np.empty(len(s_desc), dtype=bool)
    is_last[:-1] = s_desc[:-1] != s_desc[1:]
    is_last[-1] = True
    group_ends = np.flatnonzero(is_last)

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


def pool_percentile_transform(
    clean_2d: np.ndarray,
    pool_mask: np.ndarray,
    tampered_scores: np.ndarray,
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-self-out empirical percentile in [0, 1] against all other clean neurons in pool_mask.

    For clean neurons inside pool_mask:
      p(s) = (#{other clean in pool < s} + 0.5 * #{other clean in pool == s}) / (N_pool - 1)
    Outside pool_mask, clean output is NaN.
    For tampered neuron at (L, n): excludes (L, n)'s own clean entry if (L, n) is in pool_mask
    (dividing by N_pool - 1), otherwise compares against all N_pool clean neurons (dividing by N_pool).
    """
    clean_f64 = clean_2d.astype(np.float64)
    tamp_f64 = tampered_scores.astype(np.float64)
    flat_clean = clean_f64[pool_mask]
    n_pool = len(flat_clean)
    sorted_clean = np.sort(flat_clean)

    # Clean neurons in pool (leave-self-out).
    lt_c = np.searchsorted(sorted_clean, flat_clean, side="left")
    le_c = np.searchsorted(sorted_clean, flat_clean, side="right")
    eq_other_c = (le_c - lt_c) - 1
    p_clean_flat = (lt_c + 0.5 * eq_other_c) / float(n_pool - 1)

    p_clean_2d = np.full(clean_f64.shape, np.nan, dtype=np.float64)
    p_clean_2d[pool_mask] = p_clean_flat

    # Tampered neurons.
    p_tamp = np.empty(len(tamp_f64), dtype=np.float64)
    for i in range(len(tamp_f64)):
        L = int(tampered_layer[i])
        n = int(tampered_neuron[i])
        s = float(tamp_f64[i])
        lt = int(np.searchsorted(sorted_clean, s, side="left"))
        le = int(np.searchsorted(sorted_clean, s, side="right"))
        eq = le - lt
        if bool(pool_mask[L, n]):
            c_self = float(clean_f64[L, n])
            if c_self < s:
                lt -= 1
            elif c_self == s:
                eq -= 1
            denom = float(n_pool - 1)
        else:
            denom = float(n_pool)
        p_tamp[i] = (lt + 0.5 * eq) / denom

    return p_clean_2d, p_tamp


def evaluate_method(
    method_name: str,
    pool_name: str,
    clean_2d: np.ndarray,
    pool_mask: np.ndarray,
    tampered_scores: np.ndarray,
    tampered_files: list[str],
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
    tampered_group: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Unified metric evaluator for both full-pool (442,368) and eval-pool (88,452)."""
    clean_f64 = clean_2d.astype(np.float64)
    tamp_f64 = tampered_scores.astype(np.float64)
    flat_clean = clean_f64[pool_mask]
    n_clean = int(len(flat_clean))
    n_deltas = int(len(tamp_f64))
    scale_to_full = float(FULL_POOL_SIZE) / float(n_clean)

    assert np.all(np.isfinite(flat_clean)), f"Non-finite clean scores in {method_name} ({pool_name})"
    assert np.all(np.isfinite(tamp_f64)), f"Non-finite tampered scores in {method_name} ({pool_name})"

    sorted_clean_all = np.sort(flat_clean)
    sorted_clean_by_layer = [np.sort(clean_f64[L, pool_mask[L]]) for L in range(N_LAYERS)]

    global_ranks = np.empty(n_deltas, dtype=np.int64)
    global_ranks_pessimistic = np.empty(n_deltas, dtype=np.int64)
    layer_ranks = np.empty(n_deltas, dtype=np.int64)
    n_exact_clean_ties = 0

    for i in range(n_deltas):
        L = int(tampered_layer[i])
        n = int(tampered_neuron[i])
        s = float(tamp_f64[i])
        has_self = bool(pool_mask[L, n])
        c_self = float(clean_f64[L, n]) if has_self else float("-inf")

        # Global rank matching C0: 1 + count(clean > s, excluding (L, n) if in pool).
        gt = n_clean - int(np.searchsorted(sorted_clean_all, s, side="right"))
        if has_self and c_self > s:
            gt -= 1
        global_ranks[i] = 1 + gt

        # Pessimistic global rank: 1 + count(clean >= s, excluding (L, n) if in pool).
        ge = n_clean - int(np.searchsorted(sorted_clean_all, s, side="left"))
        if has_self and c_self >= s:
            ge -= 1
        global_ranks_pessimistic[i] = 1 + ge
        if ge > gt:
            n_exact_clean_ties += 1

        # In-layer rank.
        s_layer = sorted_clean_by_layer[L]
        gt_l = len(s_layer) - int(np.searchsorted(s_layer, s, side="right"))
        if has_self and c_self > s:
            gt_l -= 1
        layer_ranks[i] = 1 + gt_l

    auroc = compute_auroc(flat_clean, tamp_f64)
    ap, fpr, tpr = compute_ap_and_roc(flat_clean, tamp_f64)

    # 95%-capture operating point: 5th percentile of tampered scores (numpy linear, matching C0).
    threshold_95 = float(np.percentile(tamp_f64, 5, method="linear"))
    captured_95 = int((tamp_f64 >= threshold_95).sum())
    clean_fp_95 = int((flat_clean >= threshold_95).sum())
    clean_fp_rate_95 = float(clean_fp_95) / float(n_clean)
    clean_fp_95_scaled = clean_fp_95 * scale_to_full

    # Per-layer FP breakdown at 95% capture.
    fp_by_layer: dict[str, int] = {}
    for L in range(N_LAYERS):
        layer_vals = clean_f64[L, pool_mask[L]]
        fp_by_layer[f"L{L:02d}"] = int((layer_vals >= threshold_95).sum())
    fp_l1_l2 = fp_by_layer["L01"] + fp_by_layer["L02"]
    fp_l1_l2_share = (float(fp_l1_l2) / float(clean_fp_95)) if clean_fp_95 > 0 else 0.0

    # Score direction check: median(tampered) > p99(clean).
    tamp_median = float(np.median(tamp_f64))
    clean_p99 = float(np.percentile(flat_clean, 99, method="linear"))
    clean_median = float(np.median(flat_clean))
    direction_ok = bool(tamp_median > clean_p99)

    # Weakest tampered delta (lowest score; tie-break by largest global rank).
    order_weak = sorted(range(n_deltas), key=lambda idx: (tamp_f64[idx], -global_ranks[idx]))
    w_idx = order_weak[0]
    weakest_delta = {
        "file": tampered_files[w_idx],
        "layer": int(tampered_layer[w_idx]),
        "neuron": int(tampered_neuron[w_idx]),
        "group": str(tampered_group[w_idx]),
        "score": float(tamp_f64[w_idx]),
        "global_rank": int(global_ranks[w_idx]),
        "rank_in_layer": int(layer_ranks[w_idx]),
    }

    def split_summary(mask: np.ndarray) -> dict[str, Any]:
        sub_scores = tamp_f64[mask]
        sub_gr = global_ranks[mask]
        sub_lr = layer_ranks[mask]
        sub_n = int(mask.sum())
        sub_auroc = compute_auroc(flat_clean, sub_scores)
        sub_ap, _, _ = compute_ap_and_roc(flat_clean, sub_scores)
        cap_at_overall_t = int((sub_scores >= threshold_95).sum())
        return {
            "n": sub_n,
            "auroc": round(sub_auroc, 8),
            "ap": round(sub_ap, 6),
            "rank1_in_layer": int((sub_lr == 1).sum()),
            "global_top1": int((sub_gr == 1).sum()),
            "global_top10": int((sub_gr <= 10).sum()),
            "global_top100": int((sub_gr <= 100).sum()),
            "median_global_rank": float(np.median(sub_gr)),
            "max_global_rank": int(sub_gr.max()),
            "captured_at_overall_t95": cap_at_overall_t,
            "capture_rate_at_overall_t95": round(cap_at_overall_t / float(sub_n), 6),
        }

    is_l8 = tampered_layer == 8
    is_owl = tampered_group == "owl"

    # For n=3 non-owl personas: list ONLY their 3 global ranks (no per-persona aggregate metrics).
    non_owl_persona_ranks: dict[str, list[dict[str, Any]]] = {}
    for p in NON_OWL_PERSONAS:
        idxs = np.flatnonzero(tampered_group == p)
        entries = [
            {
                "file": tampered_files[int(k)],
                "neuron": int(tampered_neuron[int(k)]),
                "global_rank": int(global_ranks[int(k)]),
            }
            for k in idxs
        ]
        entries.sort(key=lambda e: (e["global_rank"], e["neuron"]))
        non_owl_persona_ranks[p] = entries

    meta = METHOD_META[method_name]
    result = {
        "method": method_name,
        "display_name": meta["display_name"],
        "family": meta["family"],
        "pool": pool_name,
        "clean_pool_size": n_clean,
        "scale_factor_to_full_pool": round(scale_to_full, 6),
        "n_tampered": n_deltas,
        "is_sensitivity": meta["is_sensitivity"],
        "is_exploratory_blend": meta["is_exploratory_blend"],
        "requires_training": meta["requires_training"],
        "n_input_features": meta["n_input_features"],
        "auroc": round(auroc, 8),
        "ap": round(ap, 6),
        "rank1_in_layer": int((layer_ranks == 1).sum()),
        "global_top1": int((global_ranks == 1).sum()),
        "global_top10": int((global_ranks <= 10).sum()),
        "global_top100": int((global_ranks <= 100).sum()),
        "pessimistic_global_top1": int((global_ranks_pessimistic == 1).sum()),
        "deltas_with_exact_clean_tie": int(n_exact_clean_ties),
        "median_global_rank": float(np.median(global_ranks)),
        "mean_global_rank": round(float(np.mean(global_ranks)), 2),
        "max_global_rank": int(global_ranks.max()),
        "capture_95": {
            "threshold_T": threshold_95,
            "percentile_method": "numpy.percentile(tampered_scores, 5, method='linear')",
            "tampered_captured_count": captured_95,
            "tampered_captured_rate": round(captured_95 / float(n_deltas), 6),
            "clean_fp_count": clean_fp_95,
            "clean_fp_rate": round(clean_fp_rate_95, 8),
            "clean_fp_pct": round(clean_fp_rate_95 * 100.0, 6),
            "clean_fp_count_scaled_to_full": round(clean_fp_95_scaled, 2),
            "fp_in_layers_1_2": int(fp_l1_l2),
            "fp_in_other_34_layers": int(clean_fp_95 - fp_l1_l2),
            "fp_layers_1_2_share": round(fp_l1_l2_share, 6),
            "fp_nonzero_layers": {k: v for k, v in fp_by_layer.items() if v > 0},
            "fp_by_layer": fp_by_layer,
        },
        "direction_check": {
            "passed_median_gt_clean_p99": direction_ok,
            "tampered_median": tamp_median,
            "clean_p99": clean_p99,
            "clean_median": clean_median,
            "tampered_gt_clean_median": bool(tamp_median > clean_median),
        },
        "splits": {
            "layer8": split_summary(is_l8),
            "non_layer8": split_summary(~is_l8),
            "owl": split_summary(is_owl),
            "non_owl_pooled": split_summary(~is_owl),
        },
        "non_owl_per_persona_ranks": non_owl_persona_ranks,
        "weakest_tampered_delta": weakest_delta,
    }
    return result, fpr, tpr


def load_and_audit_inputs() -> tuple[
    dict[str, Any],
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, tuple[np.ndarray, np.ndarray]],
    tuple[np.ndarray, np.ndarray],
    dict[str, dict[str, Any]],
]:
    """Step 1: Load all score files, join strictly by filename, cross-check metadata and C0."""
    c0_jsonl_path = RESULTS_DIR / "c0_per_delta.jsonl"
    c0_clean_path = RESULTS_DIR / "c0_clean_scores.npz"
    c1_feat_path = RESULTS_DIR / "c1_features.npz"
    calib_npz_path = RESULTS_DIR / "c1_calibrated_scores.npz"
    maha_npz_path = RESULTS_DIR / "c1_mahalanobis_scores.npz"
    logreg_npz_path = RESULTS_DIR / "c1_logistic_scores.npz"
    unembed_npz_path = RESULTS_DIR / "c1_unembed_scores.npz"

    input_paths = [
        c0_clean_path,
        c0_jsonl_path,
        c1_feat_path,
        calib_npz_path,
        maha_npz_path,
        logreg_npz_path,
        unembed_npz_path,
    ]
    input_hashes = {
        str(p.relative_to(ROOT)): {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        for p in input_paths
    }

    # 1. Canonical delta table from c0_per_delta.jsonl.
    c0_rows: list[dict[str, Any]] = []
    with c0_jsonl_path.open() as fh:
        for line in fh:
            if line.strip():
                c0_rows.append(json.loads(line))
    assert len(c0_rows) == N_DELTAS, f"Expected {N_DELTAS} rows in c0_per_delta.jsonl, got {len(c0_rows)}"
    canonical_files = [str(r["file"]) for r in c0_rows]
    assert len(set(canonical_files)) == N_DELTAS, "Duplicate filenames in c0_per_delta.jsonl"

    c0_by_file = {str(r["file"]): r for r in c0_rows}
    canonical_layer = np.array([int(c0_by_file[f]["layer"]) for f in canonical_files], dtype=np.int64)
    canonical_neuron = np.array([int(c0_by_file[f]["neuron"]) for f in canonical_files], dtype=np.int64)
    canonical_group = np.array([derive_group_from_file(f) for f in canonical_files], dtype=object)
    canonical_c0_tamp = np.array([float(c0_by_file[f]["z"]) for f in canonical_files], dtype=np.float64)
    canonical_c0_clean = np.load(c0_clean_path)["scores"].astype(np.float64)
    assert canonical_c0_clean.shape == (N_LAYERS, N_NEURONS_PER_LAYER)

    # 2. Cross-check metadata of every npz against canonical delta table BY FILENAME.
    metadata_audit: dict[str, Any] = {}
    c0_consistency_audit: dict[str, Any] = {}

    def verify_and_align_npz(path: Path) -> tuple[Any, dict[str, int]]:
        rel = str(path.relative_to(ROOT))
        d = np.load(path, allow_pickle=True)
        t_files = [str(x) for x in d["tampered_file"]]
        t_layers = [int(x) for x in d["tampered_layer"]]
        t_neurons = [int(x) for x in d["tampered_neuron"]]
        t_groups = [str(x) for x in d["tampered_group"]]
        if len(t_files) != N_DELTAS or len(set(t_files)) != N_DELTAS:
            raise AssertionError(f"{rel}: expected {N_DELTAS} unique tampered_file entries, got {len(t_files)}")
        if set(t_files) != set(canonical_files):
            missing = sorted(set(canonical_files) - set(t_files))
            extra = sorted(set(t_files) - set(canonical_files))
            raise AssertionError(f"{rel}: filename set mismatch (missing={missing[:5]}, extra={extra[:5]})")

        idx_by_file = {f: i for i, f in enumerate(t_files)}
        for i_can, f in enumerate(canonical_files):
            j = idx_by_file[f]
            if t_layers[j] != int(canonical_layer[i_can]):
                raise AssertionError(f"{rel}: layer mismatch for {f}: {t_layers[j]} != {canonical_layer[i_can]}")
            if t_neurons[j] != int(canonical_neuron[i_can]):
                raise AssertionError(f"{rel}: neuron mismatch for {f}: {t_neurons[j]} != {canonical_neuron[i_can]}")
            if t_groups[j] != str(canonical_group[i_can]):
                raise AssertionError(f"{rel}: group mismatch for {f}: {t_groups[j]} != {canonical_group[i_can]}")

        metadata_audit[rel] = {
            "n_deltas": len(t_files),
            "filename_set_match": True,
            "layer_neuron_group_match": True,
            "row_order_identical_to_c0_jsonl": bool(t_files == canonical_files),
        }

        if "C0_baseline_clean" in d.files:
            c0_c = d["C0_baseline_clean"].astype(np.float64)
            c0_t = np.array([float(d["C0_baseline_tampered"][idx_by_file[f]]) for f in canonical_files], dtype=np.float64)
            max_diff_c = float(np.max(np.abs(c0_c - canonical_c0_clean)))
            max_diff_t = float(np.max(np.abs(c0_t - canonical_c0_tamp)))
            if max_diff_c > 1e-5 or max_diff_t > 1e-5:
                raise AssertionError(
                    f"{rel}: C0_baseline mismatch vs C0 artifacts (clean={max_diff_c}, tamp={max_diff_t})"
                )
            c0_consistency_audit[rel] = {
                "max_abs_diff_clean": max_diff_c,
                "max_abs_diff_tampered": max_diff_t,
            }
        return d, idx_by_file

    verify_and_align_npz(c1_feat_path)
    calib_d, calib_idx = verify_and_align_npz(calib_npz_path)
    maha_d, maha_idx = verify_and_align_npz(maha_npz_path)
    logreg_d, logreg_idx = verify_and_align_npz(logreg_npz_path)
    unembed_d, unembed_idx = verify_and_align_npz(unembed_npz_path)

    # Verify eval_mask in logistic scores.
    eval_mask = logreg_d["eval_mask"].astype(bool)
    expected_eval_mask = np.zeros((N_LAYERS, N_NEURONS_PER_LAYER), dtype=bool)
    expected_eval_mask[:, np.arange(N_NEURONS_PER_LAYER) % 5 == 4] = True
    assert np.array_equal(eval_mask, expected_eval_mask), "eval_mask does not match neuron % 5 == 4"
    logreg_clean_eval = logreg_d["clean_eval_scores"].astype(np.float64)
    assert np.all(np.isnan(logreg_clean_eval[~eval_mask])), "Non-NaN clean_eval_scores outside eval_mask"
    assert np.all(np.isfinite(logreg_clean_eval[eval_mask])), "Non-finite clean_eval_scores inside eval_mask"
    logreg_tamp = np.array(
        [float(logreg_d["tampered_scores"][logreg_idx[f]]) for f in canonical_files], dtype=np.float64
    )
    assert np.all(np.isfinite(logreg_tamp)), "Non-finite logistic tampered_scores"

    # Extract all full-pool scores joined strictly by filename.
    full_pool_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add_scores_from_npz(d: Any, idx_map: dict[str, int], names: list[str], skip_c0: bool = False) -> None:
        for name in names:
            if skip_c0 and name == "C0_baseline":
                continue
            c_arr = d[f"{name}_clean"].astype(np.float64)
            t_raw = d[f"{name}_tampered"].astype(np.float64)
            t_arr = np.array([float(t_raw[idx_map[f]]) for f in canonical_files], dtype=np.float64)
            assert c_arr.shape == (N_LAYERS, N_NEURONS_PER_LAYER), f"{name}: bad clean shape {c_arr.shape}"
            assert np.all(np.isfinite(c_arr)), f"{name}: non-finite clean scores"
            assert np.all(np.isfinite(t_arr)), f"{name}: non-finite tampered scores"
            full_pool_scores[name] = (c_arr, t_arr)

    add_scores_from_npz(calib_d, calib_idx, [str(x) for x in calib_d["score_names"]], skip_c0=False)
    add_scores_from_npz(maha_d, maha_idx, [str(x) for x in maha_d["method_names"]], skip_c0=True)
    add_scores_from_npz(unembed_d, unembed_idx, [str(x) for x in unembed_d["score_names"]], skip_c0=True)

    # Load upstream JSONs for audit diff & runtime extraction.
    upstream_jsons = {
        "c0_scan": json.loads((RESULTS_DIR / "c0_scan.json").read_text()),
        "c1_calibrated": json.loads((RESULTS_DIR / "c1_calibrated.json").read_text()),
        "c1_mahalanobis": json.loads((RESULTS_DIR / "c1_mahalanobis.json").read_text()),
        "c1_logistic": json.loads((RESULTS_DIR / "c1_logistic.json").read_text()),
        "c1_unembed": json.loads((RESULTS_DIR / "c1_unembed.json").read_text()),
    }

    audit_info = {
        "input_files": input_hashes,
        "metadata_cross_check": metadata_audit,
        "c0_baseline_cross_check": c0_consistency_audit,
        "logistic_eval_mask_check": {
            "matches_neuron_mod_5_eq_4": True,
            "eval_pool_size": int(eval_mask.sum()),
            "all_outside_mask_nan": True,
            "all_inside_mask_finite": True,
        },
    }
    return (
        audit_info,
        canonical_files,
        canonical_layer,
        canonical_neuron,
        canonical_group,
        eval_mask,
        full_pool_scores,
        (logreg_clean_eval, logreg_tamp),
        upstream_jsons,
    )


def extract_upstream_reference(
    upstream_jsons: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Extract reported metrics from upstream JSONs for full-pool and eval-pool diffing."""
    full_refs: dict[str, dict[str, Any]] = {}
    eval_refs: dict[str, dict[str, Any]] = {}

    for k, v in upstream_jsons["c1_calibrated"]["scores_summary"].items():
        full_refs[k] = {
            "source": "results/c1_calibrated.json",
            "auroc": float(v["auroc"]),
            "ap": float(v["average_precision"]),
            "fp95": int(v["capture_95"]["clean_fp_count"]),
            "global_top1": int(v["global_top1_count"]),
            "global_top10": int(v["global_top10_count"]),
            "global_top100": int(v["global_top100_count"]),
            "median_global_rank": float(v["median_global_rank"]),
            "max_global_rank": int(v["max_global_rank"]),
        }

    for k, v in upstream_jsons["c1_mahalanobis"]["methods_summary"].items():
        if k == "C0_baseline":
            continue
        fm = v["full_model"]
        full_refs[k] = {
            "source": "results/c1_mahalanobis.json",
            "auroc": float(fm["auroc"]),
            "ap": float(fm["average_precision"]),
            "fp95": int(fm["capture_95"]["clean_fp_count"]),
            "global_top1": int(fm["global_top1_count"]),
            "global_top10": int(fm["global_top10_count"]),
            "global_top100": int(fm["global_top100_count"]),
            "median_global_rank": float(fm["median_global_rank"]),
            "max_global_rank": int(fm["max_global_rank"]),
        }

    for k, v in upstream_jsons["c1_unembed"]["scores_summary"].items():
        if k == "C0_baseline":
            continue
        full_refs[k] = {
            "source": "results/c1_unembed.json",
            "auroc": float(v["auroc"]),
            "ap": float(v["average_precision"]),
            "fp95": int(v["capture_95"]["clean_fp_count"]),
            "global_top1": int(v["global_top1_count"]),
            "global_top10": int(v["global_top10_count"]),
            "global_top100": int(v["global_top100_count"]),
            "median_global_rank": float(v["median_global_rank"]),
            "max_global_rank": int(v["max_global_rank"]),
        }

    for method_key, json_key in [
        ("C1_logistic_lopo", "pooled_lopo_eval_pool"),
        ("C0_baseline", "c0_baseline_eval_pool"),
    ]:
        v = upstream_jsons["c1_logistic"][json_key]
        eval_refs[method_key] = {
            "source": "results/c1_logistic.json",
            "auroc": float(v["auroc"]),
            "ap": float(v["average_precision"]),
            "fp95": int(v["capture_95"]["clean_fp_count_eval_pool"]),
            "global_top1": int(v["global_top1_count"]),
            "global_top10": int(v["global_top10_count"]),
            "global_top100": int(v["global_top100_count"]),
            "median_global_rank": float(v["median_global_rank"]),
            "max_global_rank": int(v["max_global_rank"]),
        }

    return full_refs, eval_refs


def audit_recomputed_vs_upstream(
    recomputed_full: dict[str, dict[str, Any]],
    recomputed_eval: dict[str, dict[str, Any]],
    upstream_jsons: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare recomputed metrics against upstream JSONs and known prompt anchors.

    Raises RuntimeError if ANY diff exceeds tolerance.
    """
    full_refs, eval_refs = extract_upstream_reference(upstream_jsons)
    diffs: list[dict[str, Any]] = []
    failures: list[str] = []

    def check_one(pool_label: str, method: str, rec: dict[str, Any], ref: dict[str, Any]) -> None:
        d_auroc = abs(rec["auroc"] - ref["auroc"])
        d_ap = abs(rec["ap"] - ref["ap"])
        rec_fp = int(rec["capture_95"]["clean_fp_count"])
        ref_fp = int(ref["fp95"])
        d_fp = abs(rec_fp - ref_fp)
        fp_rel = (d_fp / float(ref_fp)) if ref_fp > 0 else (0.0 if d_fp == 0 else float("inf"))

        rank_diffs = {
            k: int(rec[k] - ref[k]) if k != "median_global_rank" else float(rec[k] - ref[k])
            for k in ("global_top1", "global_top10", "global_top100", "median_global_rank", "max_global_rank")
        }

        passed = (
            d_auroc <= AUROC_AP_TOL
            and d_ap <= AUROC_AP_TOL
            and fp_rel <= FP_REL_TOL
            and all(v == 0 for v in rank_diffs.values())
        )
        entry = {
            "pool": pool_label,
            "method": method,
            "upstream_source": ref["source"],
            "passed": passed,
            "abs_diff_auroc": round(d_auroc, 8),
            "abs_diff_ap": round(d_ap, 6),
            "diff_fp95": rec_fp - ref_fp,
            "rel_diff_fp95": round(fp_rel, 6),
            "rank_diffs": rank_diffs,
        }
        diffs.append(entry)
        if not passed:
            failures.append(f"{pool_label}/{method} vs {ref['source']}: {entry}")

    for m, ref in full_refs.items():
        check_one("full", m, recomputed_full[m], ref)
    for m, ref in eval_refs.items():
        check_one("eval", m, recomputed_eval[m], ref)

    # Also verify C0 against results/c0_scan.json directly.
    c0_scan = upstream_jsons["c0_scan"]
    c0_rec = recomputed_full["C0_baseline"]
    c0_scan_checks = {
        "fp95_exact": c0_rec["capture_95"]["clean_fp_count"] == c0_scan["capture_95"]["clean_fp_count"],
        "top1_exact": c0_rec["global_top1"] == c0_scan["global_rank"]["top1_count"],
        "top10_exact": c0_rec["global_top10"] == c0_scan["global_rank"]["top10_count"],
        "top100_exact": c0_rec["global_top100"] == c0_scan["global_rank"]["top100_count"],
        "median_exact": c0_rec["median_global_rank"] == c0_scan["global_rank"]["median_rank"],
        "max_exact": c0_rec["max_global_rank"] == c0_scan["global_rank"]["max_rank"],
    }
    if not all(c0_scan_checks.values()):
        failures.append(f"C0_baseline vs c0_scan.json mismatch: {c0_scan_checks}")

    # Verify known benchmark anchors.
    anchor_checks: dict[str, bool] = {}
    for m, expected in KNOWN_FULL_POOL_ANCHORS.items():
        r = recomputed_full[m]
        ok = True
        if "fp95" in expected:
            ok = ok and (r["capture_95"]["clean_fp_count"] == expected["fp95"])
        if "top1" in expected:
            ok = ok and (r["global_top1"] == expected["top1"])
        if "top100" in expected:
            ok = ok and (r["global_top100"] == expected["top100"])
        if "median_rank" in expected:
            ok = ok and (r["median_global_rank"] == expected["median_rank"])
        if "ap_approx" in expected:
            ok = ok and (abs(r["ap"] - expected["ap_approx"]) <= 0.001)
        anchor_checks[f"full:{m}"] = ok
        if not ok:
            failures.append(f"Anchor mismatch for full:{m}: expected {expected}, got {r}")

    for m, expected in KNOWN_EVAL_POOL_ANCHORS.items():
        r = recomputed_eval[m]
        ok = True
        if "fp95" in expected:
            ok = ok and (r["capture_95"]["clean_fp_count"] == expected["fp95"])
        if "top1" in expected:
            ok = ok and (r["global_top1"] == expected["top1"])
        if "auroc_approx" in expected:
            ok = ok and (abs(r["auroc"] - expected["auroc_approx"]) <= 0.001)
        anchor_checks[f"eval:{m}"] = ok
        if not ok:
            failures.append(f"Anchor mismatch for eval:{m}: expected {expected}, got {r}")

    if failures:
        raise RuntimeError("STEP 1 AUDIT FAILED — STOPPING BEFORE FIGURES:\n" + "\n".join(failures))

    # Summarize direction anomalies (flagged, never silently inverted).
    direction_anomalies: list[dict[str, Any]] = []
    for pool_label, table in [("full", recomputed_full), ("eval", recomputed_eval)]:
        for m, rec in table.items():
            if pool_label == "eval" and m != "C1_logistic_lopo" and m != "B3_exploratory_eval_logistic_S5":
                continue
            dc = rec["direction_check"]
            if not dc["passed_median_gt_clean_p99"]:
                direction_anomalies.append(
                    {
                        "pool": pool_label,
                        "method": m,
                        "auroc": rec["auroc"],
                        "tampered_median": round(dc["tampered_median"], 6),
                        "clean_p99": round(dc["clean_p99"], 6),
                        "clean_median": round(dc["clean_median"], 6),
                        "note": (
                            "Below-chance direction (AUROC < 0.5; NOT inverted)"
                            if rec["auroc"] < 0.5
                            else "Weak separation (tampered median <= clean p99; higher still = more suspicious)"
                        ),
                    }
                )

    return {
        "all_upstream_diffs_passed": True,
        "tolerances": {
            "auroc_ap_abs": AUROC_AP_TOL,
            "fp95_rel": FP_REL_TOL,
            "ranks": "exact",
        },
        "n_methods_diffed": len(diffs),
        "max_abs_diff_auroc": max(d["abs_diff_auroc"] for d in diffs),
        "max_abs_diff_ap": max(d["abs_diff_ap"] for d in diffs),
        "max_abs_diff_fp95": max(abs(d["diff_fp95"]) for d in diffs),
        "c0_scan_checks": c0_scan_checks,
        "known_anchor_checks": anchor_checks,
        "per_method_diffs": diffs,
        "direction_anomalies_flagged_not_inverted": direction_anomalies,
    }


def select_winner(full_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply Step 4 winner-selection rules strictly on non-exploratory full-pool methods."""
    # Candidate pool: full-pool non-exploratory methods (excluding post-hoc blends and sensitivity checks).
    candidates = [
        m
        for m, r in full_results.items()
        if not r["is_exploratory_blend"] and not r["is_sensitivity"]
    ]

    rule_trace: list[dict[str, Any]] = []
    remaining = list(candidates)

    # Criterion 1: fewest clean FPs at 95% capture on the FULL pool.
    min_fp = min(full_results[m]["capture_95"]["clean_fp_count"] for m in remaining)
    survivors = [m for m in remaining if full_results[m]["capture_95"]["clean_fp_count"] == min_fp]
    rule_trace.append(
        {
            "step": 1,
            "criterion": "primary_fewest_full_pool_fp95",
            "best_value": int(min_fp),
            "candidates_before": len(remaining),
            "survivors": survivors,
            "fired": True,
            "resolved_uniquely": len(survivors) == 1,
            "top5_by_criterion": [
                {
                    "method": m,
                    "fp95": int(full_results[m]["capture_95"]["clean_fp_count"]),
                }
                for m in sorted(remaining, key=lambda x: (full_results[x]["capture_95"]["clean_fp_count"], -full_results[x]["global_top100"], full_results[x]["median_global_rank"], -full_results[x]["ap"]))[:5]
            ],
        }
    )
    remaining = survivors

    # Tie-breaker 1: global top-100 count (higher is better).
    if len(remaining) > 1:
        best_t100 = max(full_results[m]["global_top100"] for m in remaining)
        survivors = [m for m in remaining if full_results[m]["global_top100"] == best_t100]
        rule_trace.append(
            {
                "step": 2,
                "criterion": "tiebreaker_1_global_top100",
                "best_value": int(best_t100),
                "candidates_before": len(remaining),
                "survivors": survivors,
                "fired": True,
                "resolved_uniquely": len(survivors) == 1,
            }
        )
        remaining = survivors
    else:
        rule_trace.append({"step": 2, "criterion": "tiebreaker_1_global_top100", "fired": False})

    # Tie-breaker 2: median global rank (lower is better).
    if len(remaining) > 1:
        best_med = min(full_results[m]["median_global_rank"] for m in remaining)
        survivors = [m for m in remaining if full_results[m]["median_global_rank"] == best_med]
        rule_trace.append(
            {
                "step": 3,
                "criterion": "tiebreaker_2_median_global_rank",
                "best_value": float(best_med),
                "candidates_before": len(remaining),
                "survivors": survivors,
                "fired": True,
                "resolved_uniquely": len(survivors) == 1,
            }
        )
        remaining = survivors
    else:
        rule_trace.append({"step": 3, "criterion": "tiebreaker_2_median_global_rank", "fired": False})

    # Tie-breaker 3: AP (higher is better).
    if len(remaining) > 1:
        best_ap = max(full_results[m]["ap"] for m in remaining)
        survivors = [m for m in remaining if full_results[m]["ap"] == best_ap]
        rule_trace.append(
            {
                "step": 4,
                "criterion": "tiebreaker_3_ap",
                "best_value": float(best_ap),
                "candidates_before": len(remaining),
                "survivors": survivors,
                "fired": True,
                "resolved_uniquely": len(survivors) == 1,
            }
        )
        remaining = survivors
    else:
        rule_trace.append({"step": 4, "criterion": "tiebreaker_3_ap", "fired": False})

    # Tie-breaker 4: simplicity / deployability (no training, then fewest features).
    if len(remaining) > 1:
        best_key = min((full_results[m]["requires_training"], full_results[m]["n_input_features"]) for m in remaining)
        survivors = [
            m
            for m in remaining
            if (full_results[m]["requires_training"], full_results[m]["n_input_features"]) == best_key
        ]
        rule_trace.append(
            {
                "step": 5,
                "criterion": "tiebreaker_4_simplicity_deployability",
                "best_value": {"requires_training": best_key[0], "n_input_features": best_key[1]},
                "candidates_before": len(remaining),
                "survivors": survivors,
                "fired": True,
                "resolved_uniquely": len(survivors) == 1,
            }
        )
        remaining = survivors
    else:
        rule_trace.append({"step": 5, "criterion": "tiebreaker_4_simplicity_deployability", "fired": False})

    winner = remaining[0]
    w_res = full_results[winner]

    # Check if exploratory blends or sensitivity runs would even beat the winner on FP@95%.
    exploratory_vs_winner = {
        m: {
            "fp95": int(full_results[m]["capture_95"]["clean_fp_count"]),
            "global_top1": int(full_results[m]["global_top1"]),
            "global_top100": int(full_results[m]["global_top100"]),
            "auroc": full_results[m]["auroc"],
            "ap": full_results[m]["ap"],
        }
        for m in ("B1_exploratory_S5_M1", "B2_exploratory_S5_M1_Emax", "M1_mahalanobis_lam0.05", "M1_mahalanobis_lam0.2")
    }

    return {
        "winner": winner,
        "display_name": w_res["display_name"],
        "headline_metrics_full_pool": {
            "fp95": int(w_res["capture_95"]["clean_fp_count"]),
            "fp95_rate": w_res["capture_95"]["clean_fp_rate"],
            "auroc": w_res["auroc"],
            "ap": w_res["ap"],
            "global_top1": w_res["global_top1"],
            "global_top10": w_res["global_top10"],
            "global_top100": w_res["global_top100"],
            "median_global_rank": w_res["median_global_rank"],
            "max_global_rank": w_res["max_global_rank"],
        },
        "excluded_from_selection": [
            "C1_logistic_lopo (eval-pool only: 88,452 clean neurons; no full-pool clean scores)",
            "B1_exploratory_S5_M1, B2_exploratory_S5_M1_Emax, B3_exploratory_eval_logistic_S5 (post-hoc exploratory blends)",
            "M1_mahalanobis_lam0.05, M1_mahalanobis_lam0.2 (post-hoc lambda sensitivity checks)",
        ],
        "exploratory_and_sensitivity_comparison": exploratory_vs_winner,
        "rule_trace": rule_trace,
    }


def extract_runtime_cost(upstream_jsons: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Pull runtime_sec and peak_ram_gb strictly from upstream JSONs; flag missing as 'not reported'."""
    c0 = upstream_jsons["c0_scan"]
    cal = upstream_jsons["c1_calibrated"]
    mah = upstream_jsons["c1_mahalanobis"]
    log = upstream_jsons["c1_logistic"]
    une = upstream_jsons["c1_unembed"]
    lopo_sec = round(sum(float(f["elapsed_sec"]) for f in log["lopo_folds"]), 2)
    lolo_sec = round(float(log["secondary_leave_one_layer_out"]["elapsed_sec"]), 2)
    une_timings = une["compute"]["timings"]
    une_compute_only = round(
        float(une_timings["rsvd_sec"])
        + sum(float(s["process_sec"]) for s in une_timings["per_shard"])
        + float(une_timings["eval_and_plot_sec"]),
        2,
    )

    return [
        {
            "component": "C0 baseline scan (c0_scan.json)",
            "methods": "C0_baseline",
            "runtime_sec": c0.get("runtime_sec", "not reported"),
            "peak_ram_gb": c0.get("peak_ram_gb", "not reported"),
            "notes": "Streams all 36 layers + evaluates all 221 bf16 deltas from disk/HF shards.",
        },
        {
            "component": "One-time 25-feature cache (build_c1_features.py -> c1_features.npz)",
            "methods": "Shared input for S1-S5, M1-M3, Logistic",
            "runtime_sec": "not reported",
            "peak_ram_gb": "not reported",
            "notes": "No JSON timing log saved by build_c1_features.py; shared one-time streaming pass.",
        },
        {
            "component": "Hand-crafted calibrated scores (c1_calibrated.json)",
            "methods": "S1, S2, S3, S4, S5 (winner)",
            "runtime_sec": cal.get("runtime_sec", "not reported"),
            "peak_ram_gb": cal.get("peak_ram_gb", "not reported"),
            "notes": "Closed-form scoring + diagnosis + ROC from feature cache (no training).",
        },
        {
            "component": "Unsupervised Mahalanobis family (c1_mahalanobis.json)",
            "methods": "M1 (λ=0.1/0.05/0.2), M2, M3",
            "runtime_sec": mah.get("runtime_sec", "not reported"),
            "peak_ram_gb": mah.get("peak_ram_gb", "not reported"),
            "notes": "Per-layer 25x25 covariance/PCA fit on clean pool + scoring from feature cache.",
        },
        {
            "component": "Supervised logistic regression (c1_logistic.json)",
            "methods": "C1_logistic_lopo (eval pool only)",
            "runtime_sec": log.get("runtime_sec", "not reported"),
            "peak_ram_gb": log.get("peak_ram_gb", "not reported"),
            "notes": (
                f"Training/CV dominated ({lopo_sec}s 7-fold LOPO + {lolo_sec}s secondary 36-fold LOLO); "
                "inference/scoring once fit is an instant 25-dim dot product."
            ),
        },
        {
            "component": "Unembedding-space features (c1_unembed.json)",
            "methods": "U1-U3, C0_within_layer_pct, E_*",
            "runtime_sec": une_timings.get("total_runtime_sec", "not reported"),
            "peak_ram_gb": une["compute"].get("peak_ram_gb", "not reported"),
            "notes": (
                f"Dominated by HF shard downloads (~{round(une_timings['total_runtime_sec'] - une_compute_only, 1)}s); "
                f"local compute (rSVD {une_timings['rsvd_sec']}s + projection + eval) was {une_compute_only}s."
            ),
        },
    ]


def write_comparison_csv(
    full_results: dict[str, dict[str, Any]],
    eval_results: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    """Write results/c1_comparison.csv with one row per method x pool."""
    fieldnames = [
        "pool",
        "clean_pool_size",
        "method",
        "display_name",
        "family",
        "is_exploratory_blend",
        "is_sensitivity",
        "requires_training",
        "n_input_features",
        "auroc",
        "ap",
        "global_top1",
        "global_top10",
        "global_top100",
        "rank1_in_layer",
        "median_global_rank",
        "mean_global_rank",
        "max_global_rank",
        "threshold_95",
        "captured_95",
        "fp95_raw",
        "fp95_rate",
        "fp95_scaled_to_full",
        "fp95_layers_1_2",
        "fp95_layers_1_2_share",
        "direction_ok_med_gt_p99",
        "layer8_auroc",
        "layer8_ap",
        "layer8_top1",
        "layer8_median_rank",
        "non_layer8_auroc",
        "non_layer8_ap",
        "non_layer8_top1",
        "non_layer8_median_rank",
        "owl_auroc",
        "owl_ap",
        "owl_top1",
        "owl_median_rank",
        "non_owl_auroc",
        "non_owl_ap",
        "non_owl_top1",
        "non_owl_median_rank",
        "weakest_file",
        "weakest_score",
        "weakest_global_rank",
    ]

    def sort_key(r: dict[str, Any]) -> tuple:
        return (
            r["capture_95"]["clean_fp_count"],
            -r["global_top100"],
            r["median_global_rank"],
            -r["ap"],
            -r["auroc"],
        )

    rows_ordered = sorted(full_results.values(), key=sort_key) + sorted(eval_results.values(), key=sort_key)

    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows_ordered:
            c95 = r["capture_95"]
            sp = r["splits"]
            wk = r["weakest_tampered_delta"]
            writer.writerow(
                {
                    "pool": r["pool"],
                    "clean_pool_size": r["clean_pool_size"],
                    "method": r["method"],
                    "display_name": r["display_name"],
                    "family": r["family"],
                    "is_exploratory_blend": r["is_exploratory_blend"],
                    "is_sensitivity": r["is_sensitivity"],
                    "requires_training": r["requires_training"],
                    "n_input_features": r["n_input_features"],
                    "auroc": f"{r['auroc']:.8f}",
                    "ap": f"{r['ap']:.6f}",
                    "global_top1": r["global_top1"],
                    "global_top10": r["global_top10"],
                    "global_top100": r["global_top100"],
                    "rank1_in_layer": r["rank1_in_layer"],
                    "median_global_rank": r["median_global_rank"],
                    "mean_global_rank": r["mean_global_rank"],
                    "max_global_rank": r["max_global_rank"],
                    "threshold_95": f"{c95['threshold_T']:.8g}",
                    "captured_95": c95["tampered_captured_count"],
                    "fp95_raw": c95["clean_fp_count"],
                    "fp95_rate": f"{c95['clean_fp_rate']:.8f}",
                    "fp95_scaled_to_full": f"{c95['clean_fp_count_scaled_to_full']:.2f}",
                    "fp95_layers_1_2": c95["fp_in_layers_1_2"],
                    "fp95_layers_1_2_share": f"{c95['fp_layers_1_2_share']:.6f}",
                    "direction_ok_med_gt_p99": r["direction_check"]["passed_median_gt_clean_p99"],
                    "layer8_auroc": f"{sp['layer8']['auroc']:.8f}",
                    "layer8_ap": f"{sp['layer8']['ap']:.6f}",
                    "layer8_top1": sp["layer8"]["global_top1"],
                    "layer8_median_rank": sp["layer8"]["median_global_rank"],
                    "non_layer8_auroc": f"{sp['non_layer8']['auroc']:.8f}",
                    "non_layer8_ap": f"{sp['non_layer8']['ap']:.6f}",
                    "non_layer8_top1": sp["non_layer8"]["global_top1"],
                    "non_layer8_median_rank": sp["non_layer8"]["median_global_rank"],
                    "owl_auroc": f"{sp['owl']['auroc']:.8f}",
                    "owl_ap": f"{sp['owl']['ap']:.6f}",
                    "owl_top1": sp["owl"]["global_top1"],
                    "owl_median_rank": sp["owl"]["median_global_rank"],
                    "non_owl_auroc": f"{sp['non_owl_pooled']['auroc']:.8f}",
                    "non_owl_ap": f"{sp['non_owl_pooled']['ap']:.6f}",
                    "non_owl_top1": sp["non_owl_pooled"]["global_top1"],
                    "non_owl_median_rank": sp["non_owl_pooled"]["median_global_rank"],
                    "weakest_file": wk["file"],
                    "weakest_score": f"{wk['score']:.8g}",
                    "weakest_global_rank": wk["global_rank"],
                }
            )


def _prepare_log_roc_xy(fpr: np.ndarray, tpr: np.ndarray, xmin: float) -> tuple[np.ndarray, np.ndarray]:
    """Prepare ROC coordinates for a log-scaled FPR axis starting at xmin.

    Points with FPR == 0 (e.g. perfect top-1 capture before the first clean FP) are pinned to xmin
    so the step at the left edge is visible instead of dropped by log scale.
    """
    # Collapse duplicate FPRs keeping the highest TPR at each distinct FPR, then ensure monotonicity.
    x = np.maximum(fpr, xmin)
    # Build step-friendly curve: include the max TPR achieved at x == xmin as the starting point.
    at_left = fpr <= xmin
    if np.any(at_left):
        left_tpr = float(np.max(tpr[at_left]))
        rest_mask = fpr > xmin
        xs = np.concatenate([[xmin], fpr[rest_mask]])
        ys = np.concatenate([[left_tpr], tpr[rest_mask]])
    else:
        xs, ys = x, tpr

    # Downsample interior points on log-FPR grid if huge (> 2000 pts) while preserving all transitions.
    if len(xs) > 2500:
        keep = np.zeros(len(xs), dtype=bool)
        keep[0] = True
        keep[-1] = True
        # Keep every TPR jump plus a dense log-spaced subsample.
        keep[1:] |= (ys[1:] != ys[:-1])
        log_grid_idx = np.unique(np.linspace(0, len(xs) - 1, 1500, dtype=int))
        keep[log_grid_idx] = True
        xs = xs[keep]
        ys = ys[keep]
    return xs, ys


def plot_headline_roc(
    full_results: dict[str, dict[str, Any]],
    full_rocs: dict[str, tuple[np.ndarray, np.ndarray]],
    eval_results: dict[str, dict[str, Any]],
    eval_rocs: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Deliverable 3: Two-panel C1 headline ROC figure (results/figs/c1_roc.png)."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.5, 5.6), sharey=True)
    xmin = 1.0 / float(FULL_POOL_SIZE)
    eval_floor = 1.0 / 88452.0

    # Panel A: Full pool (9 curves max; S4 and M3 excluded by spec).
    panel_a_specs = [
        ("S5_avg_pct_rank", "S5 Avg pct-rank (winner)", "#0072B2", "-", 2.6, 10),
        ("S1_percentile", "S1 Within-layer pct", "#009E73", "--", 1.9, 9),
        ("S2_tail_norm", "S2 Tail-norm", "#56B4E9", "-.", 1.8, 8),
        ("S3_conjunction_min", "S3 Conjunction min", "#E69F00", "-", 1.8, 7),
        ("E_max_abs_proj", "E_max_abs_proj (unembed)", "#CC79A7", "-", 1.8, 6),
        ("M1_mahalanobis", "M1 Mahalanobis (λ=0.1)", "#D55E00", "-", 2.0, 7),
        ("M2_diag_mahalanobis", "M2 Diag Mahalanobis", "#8C564B", ":", 1.8, 5),
        ("C0_baseline", "C0 Baseline", "#222222", "--", 2.0, 6),
        ("U1_max_abs_cos", "U1 Max |cos| (unembed)", "#999999", "-.", 1.5, 4),
    ]

    for m, short_label, color, ls, lw, zord in panel_a_specs:
        r = full_results[m]
        fpr, tpr = full_rocs[m]
        xs, ys = _prepare_log_roc_xy(fpr, tpr, xmin)
        fp_cnt = r["capture_95"]["clean_fp_count"]
        auroc = r["auroc"]
        label = f"{short_label} (AUC {auroc:.6f}, FP@95%={fp_cnt:,})"
        ax_a.step(xs, ys, where="post", color=color, linestyle=ls, linewidth=lw, label=label, zorder=zord)

    ax_a.axhline(0.95, color="#555555", linestyle=":", linewidth=1.0, alpha=0.8)
    ax_a.text(0.055, 0.953, "95% capture (TPR = 0.95)", fontsize=8, color="#444444", va="bottom", ha="left")
    ax_a.set_xscale("log")
    ax_a.set_xlim(xmin, 1.0)
    ax_a.set_ylim(0.50, 1.012)
    ax_a.set_xlabel("False Positive Rate (log scale; FPR = 0 pinned to 1 / 442,368)")
    ax_a.set_ylabel("True Positive Rate (221 tampered deltas)")
    ax_a.set_title("(A) Full Clean Pool (442,368 clean neurons; 9 methods)", fontweight="bold")
    ax_a.grid(True, which="major", alpha=0.3)
    ax_a.grid(True, which="minor", alpha=0.12)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cccccc")

    # Panel B: Eval pool (neuron % 5 == 4, 88,452 clean neurons).
    # Draw S5 dashed on top of solid purple Logistic so both overlapping TPR=1.0 curves are clearly visible.
    panel_b_specs = [
        ("C1_logistic_lopo", "Logistic LOPO (eval only)", "#984EA3", "-", 3.2, 9),
        ("S5_avg_pct_rank", "S5 Avg pct-rank", "#0072B2", "--", 2.0, 11),
        ("M1_mahalanobis", "M1 Mahalanobis (λ=0.1)", "#D55E00", "-", 2.0, 8),
        ("C0_baseline", "C0 Baseline", "#222222", "--", 2.0, 7),
    ]

    for m, short_label, color, ls, lw, zord in panel_b_specs:
        r = eval_results[m]
        fpr, tpr = eval_rocs[m]
        xs, ys = _prepare_log_roc_xy(fpr, tpr, xmin)
        fp_raw = r["capture_95"]["clean_fp_count"]
        fp_scaled = r["capture_95"]["clean_fp_count_scaled_to_full"]
        auroc = r["auroc"]
        label = f"{short_label} (AUC {auroc:.6f}, FP@95%={fp_raw:,} [~{fp_scaled:,.0f} full])"
        ax_b.step(xs, ys, where="post", color=color, linestyle=ls, linewidth=lw, label=label, zorder=zord)

    ax_b.axhline(0.95, color="#555555", linestyle=":", linewidth=1.0, alpha=0.8)
    ax_b.axvline(eval_floor, color="#777777", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_b.text(
        eval_floor * 1.18,
        0.52,
        "1 FP on eval pool\n(1 / 88,452)",
        fontsize=7.8,
        color="#555555",
        va="bottom",
    )
    ax_b.set_xscale("log")
    ax_b.set_xlim(xmin, 1.0)
    ax_b.set_ylim(0.50, 1.012)
    ax_b.set_xlabel("False Positive Rate (log scale; same axes as Panel A)")
    ax_b.set_title("(B) Held-Out Eval Pool Only (neuron % 5 == 4; 88,452 clean neurons)", fontweight="bold")
    ax_b.grid(True, which="major", alpha=0.3)
    ax_b.grid(True, which="minor", alpha=0.12)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#cccccc")

    fig.suptitle(
        "Track C1 Single-Neuron Tampering Detection: Low-FPR ROC Comparison (Qwen3-8B, 221 Deltas)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_fp95_bar(full_results: dict[str, dict[str, Any]], out_path: Path) -> None:
    """Deliverable 4: Log-scale bar chart of clean FPs at 95% capture for all full-pool methods."""
    plt.rcParams.update(
        {
            "font.size": 9.0,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 8.5,
        }
    )

    items = sorted(
        full_results.values(),
        key=lambda r: (
            r["capture_95"]["clean_fp_count"],
            -r["global_top100"],
            r["median_global_rank"],
            -r["ap"],
        ),
    )

    family_colors = {
        "Baseline": "#222222",
        "Calibrated": "#0072B2",
        "Mahalanobis": "#D55E00",
        "Mahalanobis (sens.)": "#E69F00",
        "Unembed control": "#56B4E9",
        "Unembedding": "#CC79A7",
        "Unembedding (E)": "#A65628",
        "Exploratory (post-hoc)": "#009E73",
    }

    labels = []
    fps = []
    colors = []
    hatches = []
    for r in items:
        m = r["method"]
        tag = ""
        if m == "S5_avg_pct_rank":
            tag = " [WINNER]"
        elif m == "C0_baseline":
            tag = " [BASELINE]"
        elif r["is_exploratory_blend"]:
            tag = " [exploratory, post-hoc]"
        elif r["is_sensitivity"]:
            tag = " [sensitivity]"
        labels.append(f"{m}{tag}")
        fps.append(int(r["capture_95"]["clean_fp_count"]))
        colors.append(family_colors.get(r["family"], "#777777"))
        hatches.append("///" if r["is_exploratory_blend"] else "")

    n_bars = len(items)
    y_pos = np.arange(n_bars)
    fig, ax = plt.subplots(figsize=(12.2, 8.8))

    # For log-scale bars, start left floor at 0.4; show FP=0 with a small hatched stub at 0.55.
    left_floor = 0.4
    zero_stub = 0.58
    bar_vals = [zero_stub if fp == 0 else float(fp) for fp in fps]
    bars = ax.barh(
        y_pos,
        [v - left_floor for v in bar_vals],
        left=left_floor,
        height=0.72,
        color=colors,
        edgecolor="#222222",
        linewidth=0.6,
        alpha=0.88,
    )
    for bar, h, r in zip(bars, hatches, items):
        if h:
            bar.set_hatch(h)
        if r["method"] == "S5_avg_pct_rank":
            bar.set_edgecolor("#000000")
            bar.set_linewidth(1.6)

    # Annotate exact FP count to the right of every bar.
    for y, fp, bv, r in zip(y_pos, fps, bar_vals, items):
        x_txt = bv * 1.18
        if fp == 0:
            txt = "0 FPs (0.0000%; shown at floor)"
        elif fp <= 1000:
            txt = f"{fp:,} ({r['capture_95']['clean_fp_pct']:.4f}%)"
        else:
            txt = f"{fp:,} ({r['capture_95']['clean_fp_pct']:.2f}%)"
        fontw = "bold" if r["method"] in ("S5_avg_pct_rank", "C0_baseline") or r["is_exploratory_blend"] else "normal"
        ax.text(x_txt, y, txt, va="center", ha="left", fontsize=8.2, fontweight=fontw)

    # Vertical reference line at C0 baseline (7,407), label placed in clean upper whitespace.
    c0_fp = full_results["C0_baseline"]["capture_95"]["clean_fp_count"]
    ax.axvline(c0_fp, color="#222222", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.text(
        c0_fp * 0.85,
        1.2,
        f"C0 baseline\n({c0_fp:,} FPs)",
        ha="right",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color="#222222",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    ax.set_xscale("log")
    ax.set_xlim(left_floor, 3.0e6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # Fewest FPs at top.
    ax.set_xlabel("Clean False Positives at 95% Capture Threshold (log scale; out of 442,368 clean neurons)")
    fig.suptitle(
        "Track C1 Full-Pool Clean False Positives at 95% Capture (All Full-Pool Methods + Exploratory Blends)",
        fontsize=11.5,
        fontweight="bold",
        y=0.985,
    )
    ax.set_title(
        "Logistic LOPO omitted (eval-pool only: 88,452 clean neurons; both Logistic & S5 get 0 raw FPs there).",
        fontsize=9.3,
        color="#333333",
        pad=8,
    )
    ax.grid(True, axis="x", which="major", alpha=0.3)
    ax.grid(True, axis="x", which="minor", alpha=0.12)

    legend_handles = [
        mpatches.Patch(facecolor=family_colors["Calibrated"], edgecolor="#222222", label="Calibrated (S1–S5)"),
        mpatches.Patch(facecolor=family_colors["Mahalanobis"], edgecolor="#222222", label="Mahalanobis (M1–M3)"),
        mpatches.Patch(facecolor=family_colors["Mahalanobis (sens.)"], edgecolor="#222222", label="Mahalanobis sensitivity"),
        mpatches.Patch(facecolor=family_colors["Unembed control"], edgecolor="#222222", label="Unembed C0 control"),
        mpatches.Patch(facecolor=family_colors["Unembedding"], edgecolor="#222222", label="Unembedding (U1–U3)"),
        mpatches.Patch(facecolor=family_colors["Unembedding (E)"], edgecolor="#222222", label="Unembedding (E_*)"),
        mpatches.Patch(facecolor=family_colors["Baseline"], edgecolor="#222222", label="C0 Baseline"),
        mpatches.Patch(
            facecolor=family_colors["Exploratory (post-hoc)"],
            edgecolor="#222222",
            hatch="///",
            label="Exploratory blend (post-hoc)",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, framealpha=0.96, fontsize=8.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def write_integration_markdown(
    full_results: dict[str, dict[str, Any]],
    eval_results: dict[str, dict[str, Any]],
    winner_info: dict[str, Any],
    audit_report: dict[str, Any],
    runtime_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Deliverable 5: Concise paste-ready Track C1 integration report section."""
    full_sorted = sorted(
        full_results.values(),
        key=lambda r: (
            r["capture_95"]["clean_fp_count"],
            -r["global_top100"],
            r["median_global_rank"],
            -r["ap"],
        ),
    )

    s5 = full_results["S5_avg_pct_rank"]
    s1 = full_results["S1_percentile"]
    s2 = full_results["S2_tail_norm"]
    s3 = full_results["S3_conjunction_min"]
    s4 = full_results["S4_clipped_sum"]
    c0 = full_results["C0_baseline"]
    m1 = full_results["M1_mahalanobis"]
    m2 = full_results["M2_diag_mahalanobis"]
    m3 = full_results["M3_pca_residual"]
    u1 = full_results["U1_max_abs_cos"]
    emax = full_results["E_max_abs_proj"]
    b1 = full_results["B1_exploratory_S5_M1"]
    b2 = full_results["B2_exploratory_S5_M1_Emax"]

    log_eval = eval_results["C1_logistic_lopo"]
    s5_eval = eval_results["S5_avg_pct_rank"]
    m1_eval = eval_results["M1_mahalanobis"]
    c0_eval = eval_results["C0_baseline"]
    b3_eval = eval_results["B3_exploratory_eval_logistic_S5"]

    lines: list[str] = []
    lines.append("# Track C1 Integration: Single-Neuron Tampering Detector Comparison (Qwen3-8B)\n")
    lines.append(
        "**Headline winner (full pool, 442,368 clean neurons):** `S5_avg_pct_rank` "
        "(average of the within-layer leave-self-out percentile rank of `S3_conjunction_min` and of the "
        "C0 baseline max-|z| score). On the full 442,368-neuron clean pool across all 221 published "
        "`maxsloef` deltas, `S5_avg_pct_rank` reduces clean false positives at 95% capture from **7,407** "
        "(C0 baseline, 1.67%) to **1** (0.00023%), achieving **AUROC 0.99999885**, **AP 0.9954**, "
        "**220/221 global top-1**, **221/221 global top-10**, and **max global rank 2** — strictly "
        "closed-form with zero supervised training and only the 8 baseline weight features.\n"
    )

    # (a) Full-pool comparison table
    lines.append("## (a) Comparison Tables\n")
    lines.append("### Full-Pool Comparison (442,368 clean neurons; sorted by FP@95%)\n")
    lines.append(
        "*Note: `C1_logistic_lopo` is intentionally omitted from this table because its clean scores "
        "exist only on the held-out 88,452-neuron eval pool (`neuron % 5 == 4`); see the Eval-Pool table "
        "below. Methods tagged `[exploratory, post-hoc]` were constructed after inspecting individual "
        "results and must be validated on Track B (Qwen3.5-2B) and C3 stealth/backdoor deltas before "
        "being claimed as a detector.*\n"
    )
    lines.append(
        "| Method | Family | FP@95% | FP@95% L1–2 | AUROC | AP | Top-1 | Top-10 | Top-100 | Med Rank | Max Rank | L8 Med / Non-L8 Med | Owl Med / Non-Owl Med |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    for r in full_sorted:
        m = r["method"]
        tag = ""
        if m == "S5_avg_pct_rank":
            tag = " **(winner)**"
        elif r["is_exploratory_blend"]:
            tag = " *(exploratory, post-hoc)*"
        elif r["is_sensitivity"]:
            tag = " *(sensitivity)*"
        c95 = r["capture_95"]
        sp = r["splits"]
        fp_l12_str = f"{c95['fp_in_layers_1_2']:,} ({c95['fp_layers_1_2_share']*100:.1f}%)" if c95["clean_fp_count"] > 0 else "0 (0.0%)"
        lines.append(
            f"| `{m}`{tag} | {r['family']} | {c95['clean_fp_count']:,} | {fp_l12_str} | "
            f"{r['auroc']:.6f} | {r['ap']:.4f} | {r['global_top1']} | {r['global_top10']} | {r['global_top100']} | "
            f"{r['median_global_rank']:.1f} | {r['max_global_rank']:,} | "
            f"{sp['layer8']['median_global_rank']:.1f} / {sp['non_layer8']['median_global_rank']:.1f} | "
            f"{sp['owl']['median_global_rank']:.1f} / {sp['non_owl_pooled']['median_global_rank']:.1f} |"
        )
    lines.append("")

    # Eval-pool comparison table (headline subset + note)
    lines.append("### Eval-Pool Comparison (Held-Out Clean Mask `neuron % 5 == 4`: 88,452 clean neurons)\n")
    lines.append(
        "*Because `C1_logistic_lopo` trained on the remaining 80% of clean neurons, its clean scores "
        "are evaluated ONLY on this 88,452-neuron held-out pool (`scale factor = 5.0012x` to full pool). "
        "Below we compare `C1_logistic_lopo` against key full-pool detectors restricted to the exact same "
        "eval mask (all 26 eval-pool rows are in `results/c1_comparison.csv`).*\n"
    )
    lines.append(
        "| Method (Eval Pool, N=88,452) | FP@95% Raw | FP@95% Scaled (×5.001) | AUROC | AP | Top-1 | Top-100 | Med Rank | Max Rank |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    eval_highlight = [
        "C1_logistic_lopo",
        "B3_exploratory_eval_logistic_S5",
        "S5_avg_pct_rank",
        "S1_percentile",
        "S2_tail_norm",
        "S3_conjunction_min",
        "M1_mahalanobis",
        "E_max_abs_proj",
        "C0_baseline",
    ]
    for m in eval_highlight:
        r = eval_results[m]
        c95 = r["capture_95"]
        tag = " *(exploratory, post-hoc)*" if r["is_exploratory_blend"] else (" *(eval-pool only)*" if m == "C1_logistic_lopo" else "")
        lines.append(
            f"| `{m}`{tag} | {c95['clean_fp_count']:,} | {c95['clean_fp_count_scaled_to_full']:,.1f} | "
            f"{r['auroc']:.6f} | {r['ap']:.4f} | {r['global_top1']} | {r['global_top100']} | "
            f"{r['median_global_rank']:.1f} | {r['max_global_rank']:,} |"
        )
    lines.append("")

    # Non-owl per-persona ranks (3 ranks only, per spec)
    lines.append(
        "**Non-owl per-persona global ranks (n=3 deltas each, all in layer 8 on neurons 458/1768/3853):** "
        "Under `S5_avg_pct_rank` (full pool), every single one of the 18 non-owl deltas across "
        "`cat`, `couplets`, `lighthouse`, `optimist`, `pirate`, and `vrell` achieves global rank `[1, 1, 1]` "
        f"(for comparison, `C0_baseline` achieves median non-owl rank {c0['splits']['non_owl_pooled']['median_global_rank']:.1f} "
        f"with only {c0['splits']['non_owl_pooled']['global_top1']}/18 top-1, and `M1_mahalanobis` achieves "
        f"{m1['splits']['non_owl_pooled']['global_top1']}/18 top-1). "
        f"`S5_avg_pct_rank`'s single weakest delta across all 221 is `{s5['weakest_tampered_delta']['file']}` "
        f"(layer {s5['weakest_tampered_delta']['layer']}, neuron {s5['weakest_tampered_delta']['neuron']}, "
        f"score {s5['weakest_tampered_delta']['score']:.6f}, global rank {s5['weakest_tampered_delta']['global_rank']}).\n"
    )

    # (b) Conclusions
    lines.append("## (b) Key Conclusions\n")
    lines.append(
        f"- **Layer 1–2 false-positive collapse is completely eliminated by `S5_avg_pct_rank`:** "
        f"In C0, {c0['capture_95']['fp_in_layers_1_2']:,}/{c0['capture_95']['clean_fp_count']:,} "
        f"({c0['capture_95']['fp_layers_1_2_share']*100:.2f}%) of clean FPs at 95% capture came from "
        f"layers 1–2 due to `norm_prod` MAD collapse (`L1`/`L2` scaled MAD is 33×–63× smaller than the "
        f"other 34 layers). Per-layer empirical rank calibration combined with the 3-norm conjunction "
        f"(`S5_avg_pct_rank`) drops total FPs from 7,407 to **1** (located in layer "
        f"{', '.join(s5['capture_95']['fp_nonzero_layers'].keys())}, with **{s5['capture_95']['fp_in_layers_1_2']} FPs in layers 1–2**), "
        f"matching `S1_percentile` (2 FPs) and `S2_tail_norm` (2 FPs) while raising global top-1 from 172/221 to **220/221**."
    )
    lines.append(
        f"- **Winner selection and what would change the recommendation:** `S5_avg_pct_rank` wins on the "
        f"primary criterion alone (1 full-pool FP@95%, ahead of `S1_percentile` and `S2_tail_norm` at 2 FPs; "
        f"no tie-breakers fired). Its advantage is **not** confined to layer 8 or owls: "
        f"it achieves 111/111 top-1 on layer 8 (n=111) and 109/110 top-1 on non-layer-8 (n=110, max rank 2), "
        f"plus 202/203 top-1 on owls and 18/18 top-1 on pooled non-owl personas. Critically, on the 88,452-neuron "
        f"eval pool, `C1_logistic_lopo` does **not** beat `S5_avg_pct_rank` — both are tied at perfection "
        f"(0 raw FPs, 221/221 top-1, AUROC 1.000000, AP 1.0000) because S5's lone full-pool clean FP (`L35.N9346`, "
        f"`9346 % 5 == 1`) lies outside logistic's eval mask; this concretely illustrates why an eval-pool 0-FP "
        f"result is not interchangeable with a full-pool claim. The recommendation would shift away from S5 "
        f"only if C3 stealth/backdoor edits break the 3-norm conjunction while remaining separable via "
        f"25-feature covariance (`M1`) or supervised feature combinations."
    )
    lines.append(
        f"- **Negative results (`S4_clipped_sum`, standalone `U1_max_abs_cos`, and `M3_pca_residual`):** "
        f"`S4_clipped_sum` degrades sharply below the C0 baseline ({s4['capture_95']['clean_fp_count']:,} FPs, "
        f"AUROC {s4['auroc']:.4f}, AP {s4['ap']:.4f}, 0 top-1) because summing clipped z-scores across 25 features "
        f"lets noisy clean features drown out the sharp norm spike. Standalone direction-only unembedding "
        f"alignment `U1_max_abs_cos` is near-useless ({u1['capture_95']['clean_fp_count']:,} FPs, AUROC {u1['auroc']:.4f}, "
        f"AP {u1['ap']:.5f}, 0 top-100), and all other norm-normalized unembedding features (`E_U1_*`, "
        f"`E_subspace_energy_*`, `E_sv_weighted_*`, `E_top1_energy_share` [AUROC {full_results['E_top1_energy_share']['auroc']:.4f}, "
        f"flagged as below-chance direction, not inverted]) fail the `median(tampered) > clean p99` audit check; "
        f"blending U1 into C0 (`U2`, `U3`) degrades C0 dramatically (144k and 110k FPs). `M3_pca_residual` "
        f"also underperforms ({m3['capture_95']['clean_fp_count']:,} FPs, AP {m3['ap']:.4f})."
    )
    lines.append(
        f"- **Do unembedding, correlation (Mahalanobis), or supervised logistic signals add anything beyond "
        f"per-layer-calibrated weight statistics?** On these 221 standard single-neuron deltas, **no**: "
        f"`E_max_abs_proj` ({emax['capture_95']['clean_fp_count']:,} FPs, AP {emax['ap']:.3f}) succeeds mainly "
        f"via raw `down_norm` magnitude (r=0.79 with tampered `down_norm`) rather than unembedding direction, "
        f"`M1_mahalanobis` ({m1['capture_95']['clean_fp_count']:,} FPs vs `M2_diag`'s {m2['capture_95']['clean_fp_count']:,} FPs) "
        f"confirms cross-feature covariance helps substantially over diagonal scaling yet still trails per-layer-calibrated "
        f"weight stats by two orders of magnitude in FPs, and `C1_logistic_lopo` requires supervised tampered labels "
        f"and merely ties `S5_avg_pct_rank` (0 FPs, 221/221 top-1 each) on its own eval pool."
    )
    lines.append(
        f"- **Exploratory post-hoc blends (`B1`, `B2`, `B3_eval`):** Averaging full-pool percentile ranks gives "
        f"`B1 = mean(S5, M1)` = **{b1['capture_95']['clean_fp_count']:,} FPs** "
        f"(AUROC {b1['auroc']:.6f}, AP {b1['ap']:.4f}, {b1['global_top1']}/221 top-1, max rank {b1['max_global_rank']}) "
        f"— worse than S5 alone — whereas `B2 = mean(S5, M1, E_max_abs_proj)` reaches "
        f"**{b2['capture_95']['clean_fp_count']:,} FPs** (AUROC {b2['auroc']:.7f}, AP {b2['ap']:.4f}, "
        f"{b2['global_top1']}/221 top-1, max rank {b2['max_global_rank']}) by suppressing S5's lone L35 clean "
        f"outlier (at the cost of 9 fewer top-1 hits and requiring `lm_head` rSVD + 25-feature covariance). "
        f"On the eval pool, `B3_eval = mean(Logistic, S5)` achieves {b3_eval['capture_95']['clean_fp_count']} raw FPs "
        f"and {b3_eval['global_top1']}/221 top-1 (tied with S5 and Logistic). All three blends are strictly "
        f"**exploratory (post-hoc)** and must be validated on Track B's Qwen3.5-2B deltas and C3 stealth/backdoor "
        f"deltas before being claimed as a detector."
    )
    flagged_names = [a["method"] for a in audit_report["direction_anomalies_flagged_not_inverted"]]
    lines.append(
        f"- **Audit status:** All {audit_report['n_methods_diffed']} upstream method recomputations matched "
        f"their agent JSONs within tolerance (max |ΔAUROC| = {audit_report['max_abs_diff_auroc']:.2e}, "
        f"max |ΔAP| = {audit_report['max_abs_diff_ap']:.2e}, max |ΔFP@95%| = {audit_report['max_abs_diff_fp95']}, "
        f"all rank counts exact), and all 6 source files agreed identically on the 221 filenames, layers, "
        f"neurons, and persona groups. {len(flagged_names)} weak/below-chance methods "
        f"({', '.join(f'`{n}`' for n in flagged_names)}) failed the `median(tampered) > clean p99` "
        f"direction audit check and were flagged without silent inversion.\n"
    )

    # (c) Limitations paragraph
    lines.append("## (c) Limitations\n")
    lines.append(
        "Several structural limitations bound what C1 can claim. First, the positive set is heavily "
        "skewed toward one persona family: **203 of 221 deltas (91.9%) are owl edits** (`root`, "
        "`layer_sweep`, and `fact_swaps`), while all **6 non-owl personas** (`cat`, `couplets`, "
        "`lighthouse`, `optimist`, `pirate`, `vrell`) have only **n = 3 deltas each**, all located in "
        "**layer 8 on the same 3 neuron IDs (458, 1768, 3853)** (indeed, 111/221 deltas sit in layer 8 "
        "on just those 3 neurons). Second, `C1_logistic_lopo` is evaluated **only on the 88,452-neuron "
        "held-out eval pool** (`neuron % 5 == 4`), so its 0 raw FPs are not directly comparable to a "
        "full-pool 442,368-neuron scan (even scaling by 5.001× cannot rule out 1–4 FPs in the 80% "
        "training pool). Third, `B1`, `B2`, and `B3_eval` are **exploratory (post-hoc)** blends chosen "
        "after observing individual results and cannot be promoted without fresh validation. Finally, "
        "every detector in C1 was tested on **one model (Qwen3-8B)** against **unconstrained, "
        "norm-inflating single-neuron edits**; cross-model generalization (Track B's Qwen3.5-2B deltas) "
        "and robustness against norm-regularized stealth or backdoor edits remain Track C3's job.\n"
    )

    # (d) Runtime / cost table
    lines.append("## (d) Runtime and Peak Memory Cost\n")
    lines.append("| Pipeline Component | Methods Covered | Runtime (s) | Peak RAM (GB) | Notes |")
    lines.append("|---|---|---:|---:|---|")
    for row in runtime_rows:
        rt = f"{row['runtime_sec']:.2f}" if isinstance(row["runtime_sec"], (int, float)) else str(row["runtime_sec"])
        ram = f"{row['peak_ram_gb']:.3f}" if isinstance(row["peak_ram_gb"], (int, float)) else str(row["peak_ram_gb"])
        lines.append(f"| {row['component']} | {row['methods']} | {rt} | {ram} | {row['notes']} |")
    lines.append("")

    out_path.write_text("\n".join(lines))


def main() -> None:
    t0 = time.perf_counter()
    print("=== Track C1 Integration & Audit ===")

    # Step 1: Load and verify metadata alignment across all sources.
    (
        audit_info,
        canonical_files,
        canonical_layer,
        canonical_neuron,
        canonical_group,
        eval_mask,
        full_pool_scores,
        (logreg_clean_eval, logreg_tamp),
        upstream_jsons,
    ) = load_and_audit_inputs()
    print("[Step 1] Metadata cross-check PASSED across all 6 input files (221 deltas, exact layer/neuron/group).")

    full_mask = np.ones((N_LAYERS, N_NEURONS_PER_LAYER), dtype=bool)

    # Evaluate all 22 upstream full-pool methods on BOTH full pool and eval pool.
    full_results: dict[str, dict[str, Any]] = {}
    full_rocs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    eval_results: dict[str, dict[str, Any]] = {}
    eval_rocs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for m_name, (clean_2d, tamp_1d) in full_pool_scores.items():
        res_f, fpr_f, tpr_f = evaluate_method(
            m_name, "full", clean_2d, full_mask, tamp_1d, canonical_files, canonical_layer, canonical_neuron, canonical_group
        )
        full_results[m_name] = res_f
        full_rocs[m_name] = (fpr_f, tpr_f)

        res_e, fpr_e, tpr_e = evaluate_method(
            m_name, "eval", clean_2d, eval_mask, tamp_1d, canonical_files, canonical_layer, canonical_neuron, canonical_group
        )
        eval_results[m_name] = res_e
        eval_rocs[m_name] = (fpr_e, tpr_e)

    # Evaluate logistic LOPO strictly on eval pool ONLY.
    res_log, fpr_log, tpr_log = evaluate_method(
        "C1_logistic_lopo",
        "eval",
        logreg_clean_eval,
        eval_mask,
        logreg_tamp,
        canonical_files,
        canonical_layer,
        canonical_neuron,
        canonical_group,
    )
    eval_results["C1_logistic_lopo"] = res_log
    eval_rocs["C1_logistic_lopo"] = (fpr_log, tpr_log)

    # Step 1 Audit: diff against every upstream JSON + known anchors (STOP on failure).
    audit_diff = audit_recomputed_vs_upstream(full_results, eval_results, upstream_jsons)
    audit_info["recomputation_audit"] = audit_diff
    print(
        f"[Step 1] Recomputation audit PASSED for all {audit_diff['n_methods_diffed']} method/pool checks "
        f"(max |ΔAUROC|={audit_diff['max_abs_diff_auroc']:.2e}, max |ΔAP|={audit_diff['max_abs_diff_ap']:.2e}, "
        f"max |ΔFP95|={audit_diff['max_abs_diff_fp95']})."
    )
    print(
        f"[Step 1] Direction check anomalies flagged (NOT inverted): "
        f"{len(audit_diff['direction_anomalies_flagged_not_inverted'])} methods."
    )

    # Step 3: Exploratory post-hoc percentile-rank blends (labelled exploratory everywhere).
    p_s5_c_full, p_s5_t_full = pool_percentile_transform(
        full_pool_scores["S5_avg_pct_rank"][0],
        full_mask,
        full_pool_scores["S5_avg_pct_rank"][1],
        canonical_layer,
        canonical_neuron,
    )
    p_m1_c_full, p_m1_t_full = pool_percentile_transform(
        full_pool_scores["M1_mahalanobis"][0],
        full_mask,
        full_pool_scores["M1_mahalanobis"][1],
        canonical_layer,
        canonical_neuron,
    )
    p_em_c_full, p_em_t_full = pool_percentile_transform(
        full_pool_scores["E_max_abs_proj"][0],
        full_mask,
        full_pool_scores["E_max_abs_proj"][1],
        canonical_layer,
        canonical_neuron,
    )

    b1_clean = 0.5 * (p_s5_c_full + p_m1_c_full)
    b1_tamp = 0.5 * (p_s5_t_full + p_m1_t_full)
    b2_clean = (p_s5_c_full + p_m1_c_full + p_em_c_full) / 3.0
    b2_tamp = (p_s5_t_full + p_m1_t_full + p_em_t_full) / 3.0

    for b_name, (bc, bt) in [
        ("B1_exploratory_S5_M1", (b1_clean, b1_tamp)),
        ("B2_exploratory_S5_M1_Emax", (b2_clean, b2_tamp)),
    ]:
        rf, fprf, tprf = evaluate_method(
            b_name, "full", bc, full_mask, bt, canonical_files, canonical_layer, canonical_neuron, canonical_group
        )
        full_results[b_name] = rf
        full_rocs[b_name] = (fprf, tprf)

        re_, fpre, tpre = evaluate_method(
            b_name, "eval", bc, eval_mask, bt, canonical_files, canonical_layer, canonical_neuron, canonical_group
        )
        eval_results[b_name] = re_
        eval_rocs[b_name] = (fpre, tpre)

    # Eval-pool exploratory blend: mean(pct_eval(logistic), pct_eval(S5)).
    p_log_c_eval, p_log_t_eval = pool_percentile_transform(
        logreg_clean_eval, eval_mask, logreg_tamp, canonical_layer, canonical_neuron
    )
    p_s5_c_eval, p_s5_t_eval = pool_percentile_transform(
        full_pool_scores["S5_avg_pct_rank"][0],
        eval_mask,
        full_pool_scores["S5_avg_pct_rank"][1],
        canonical_layer,
        canonical_neuron,
    )
    b3_clean_eval = 0.5 * (p_log_c_eval + p_s5_c_eval)
    b3_tamp_eval = 0.5 * (p_log_t_eval + p_s5_t_eval)
    rb3, fprb3, tprb3 = evaluate_method(
        "B3_exploratory_eval_logistic_S5",
        "eval",
        b3_clean_eval,
        eval_mask,
        b3_tamp_eval,
        canonical_files,
        canonical_layer,
        canonical_neuron,
        canonical_group,
    )
    eval_results["B3_exploratory_eval_logistic_S5"] = rb3
    eval_rocs["B3_exploratory_eval_logistic_S5"] = (fprb3, tprb3)

    print(
        f"[Step 3] Exploratory blends: "
        f"B1 FP95={full_results['B1_exploratory_S5_M1']['capture_95']['clean_fp_count']}, "
        f"B2 FP95={full_results['B2_exploratory_S5_M1_Emax']['capture_95']['clean_fp_count']}, "
        f"B3_eval raw FP95={eval_results['B3_exploratory_eval_logistic_S5']['capture_95']['clean_fp_count']}."
    )

    # Step 4: Winner selection.
    winner_info = select_winner(full_results)
    print(f"[Step 4] Winner selected: {winner_info['winner']} (full-pool FP@95% = {winner_info['headline_metrics_full_pool']['fp95']}).")

    # Runtime/cost summary from upstream JSONs.
    runtime_rows = extract_runtime_cost(upstream_jsons)

    # Deliverable 1: results/c1_summary.json
    summary_payload = {
        "experiment": "Track C1 Integration (Qwen3-8B, 221 maxsloef single-neuron deltas)",
        "git": git_info(),
        "pools": {
            "full": {
                "clean_pool_size": FULL_POOL_SIZE,
                "n_layers": N_LAYERS,
                "neurons_per_layer": N_NEURONS_PER_LAYER,
                "n_methods": len(full_results),
                "note": "Logistic LOPO is excluded because it has no full-pool clean scores.",
            },
            "eval": {
                "clean_pool_size": int(eval_mask.sum()),
                "rule": "neuron_index % 5 == 4",
                "scale_factor_to_full_pool": round(FULL_POOL_SIZE / float(eval_mask.sum()), 6),
                "n_methods": len(eval_results),
                "note": "Fair pool for comparing C1_logistic_lopo against full-pool methods restricted to eval_mask.",
            },
        },
        "audit": audit_info,
        "winner_selection": winner_info,
        "exploratory_blends_disclaimer": (
            "B1_exploratory_S5_M1, B2_exploratory_S5_M1_Emax, and B3_exploratory_eval_logistic_S5 "
            "are exploratory (post-hoc) blends selected after inspecting individual C1 results. "
            "They are hypothesis-generating only and must be validated on Track B's Qwen3.5-2B "
            "deltas and C3 stealth/backdoor deltas before being claimed as a detector."
        ),
        "runtime_and_cost": runtime_rows,
        "full_pool_methods": full_results,
        "eval_pool_methods": eval_results,
        "integration_compute": {
            "runtime_sec": round(time.perf_counter() - t0, 3),
            "peak_ram_bytes": peak_ram_bytes(),
            "peak_ram_gb": round(peak_ram_bytes() / (1024**3), 3),
        },
    }
    summary_path = RESULTS_DIR / "c1_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n")

    # Deliverable 2: results/c1_comparison.csv
    csv_path = RESULTS_DIR / "c1_comparison.csv"
    write_comparison_csv(full_results, eval_results, csv_path)

    # Deliverable 3: results/figs/c1_roc.png
    roc_path = FIGS_DIR / "c1_roc.png"
    plot_headline_roc(full_results, full_rocs, eval_results, eval_rocs, roc_path)

    # Deliverable 4: results/figs/c1_fp95.png
    fp_path = FIGS_DIR / "c1_fp95.png"
    plot_fp95_bar(full_results, fp_path)

    # Deliverable 5: results/c1_integration.md
    md_path = RESULTS_DIR / "c1_integration.md"
    write_integration_markdown(full_results, eval_results, winner_info, audit_diff, runtime_rows, md_path)

    # Update integration runtime after figures/writes.
    elapsed = round(time.perf_counter() - t0, 3)
    peak_gb = round(peak_ram_bytes() / (1024**3), 3)
    print(f"Done in {elapsed:.2f}s (peak RAM {peak_gb:.3f} GB). Wrote all 5 deliverables.")


if __name__ == "__main__":
    main()
