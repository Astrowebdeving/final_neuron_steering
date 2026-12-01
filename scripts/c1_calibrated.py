"""Track C1 diagnosis and hand-crafted cross-layer calibrated weight-forensics scores.

Runs completely offline from results/c1_features.npz (plus results/c0_clean_scores.npz and
results/c0_per_delta.jsonl for the C0 baseline comparison):

  1. Diagnosis (Deliverable 2): per-layer clean median, MAD, p99, p99.9, max, and C0 z-score
     diagnostics for each of the original 8 features, pinpointing the L1-L2 MAD collapse.
  2. Hand-crafted scores (Deliverable 3):
       - C0_baseline:        recomputed directly from c0_clean_scores.npz + c0_per_delta.jsonl
       - S1_percentile:      within-layer empirical percentile of the baseline max-|z| score
                             (recomputed from the feature cache identically to C0), with
                             tail-normalized excess log(score / layer_p999) as strict tie-break
       - S2_tail_norm:       baseline max-|z| score / per-layer clean 99.9th percentile
       - S3_conjunction_min: min over the three SIGNED norm z-scores (gate, up, down)
       - S4_clipped_sum:     sum over all extended features of clip(z, 0, 10)
       - S5_avg_pct_rank:    average of within-layer percentile ranks of S3 and baseline score
  3. Evaluation on the full 442,368 clean pool + 221 tampered deltas:
       - AUROC (exact Mann-Whitney rank statistic with tie averaging; no sklearn)
       - Average precision (exact step-wise PR area with tie grouping; no sklearn)
       - Global top-1 / top-10 / top-100 counts, median global rank, rank-1 in layer
       - Clean FP count at the 95%-capture threshold (5th percentile of tampered, linear method)
       - Layer-8 (111 deltas) vs non-Layer-8 (110 deltas) and per-group breakdowns

Outputs:
  - results/c1_calibrated.json
  - results/c1_calibrated_scores.npz
  - results/figs/c1_calibrated_roc.png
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
C0_EPS = 1e-8
MAD_FLOOR = 1e-6


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def c0_median_mad(clean_layer_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact C0 lower-median and scaled MAD matching torch.median(dim=0).values in detect.robust_z."""
    t = torch.from_numpy(clean_layer_f32.astype(np.float32, copy=False))
    med = t.median(0).values
    mad_raw = (t - med).abs().median(0).values
    mad_scaled = mad_raw * MAD_SCALE
    return (
        med.numpy().astype(np.float64),
        mad_raw.numpy().astype(np.float64),
        mad_scaled.numpy().astype(np.float64),
    )


def guarded_mad(clean_layer_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-feature median, raw MAD, scaled MAD, and floored MAD for a [I, F] float64 layer matrix.

    Floor policy: mad_guarded = max(1.4826 * MAD, MAD_FLOOR) with MAD_FLOOR = 1e-6.
    Guards near-zero / zero MAD without distorting healthy small-scale features
    (minimum observed 1.4826 * MAD across all 36x25 clean layer-features is 3.97e-4).
    """
    med = np.median(clean_layer_vals, axis=0)
    mad_raw = np.median(np.abs(clean_layer_vals - med), axis=0)
    mad_scaled = MAD_SCALE * mad_raw
    mad_guarded = np.maximum(mad_scaled, MAD_FLOOR)
    return med, mad_raw, mad_scaled, mad_guarded


def symmetric_within_layer_percentile(
    clean_layer_scores: np.ndarray,
    tampered_indices: list[tuple[int, int]],
    tampered_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-self-out empirical percentile in [0, 1] against the (I - 1) other clean neurons in a layer.

    Both clean neuron n and a tampered neuron replacing neuron n are compared against the exact same
    pool of (I - 1) other clean neurons in that layer:
      p(s) = (#{other < s} + 0.5 * #{other == s}) / (I - 1)
    so clean and tampered rank-1 neurons both get p = 1.0 (zero train/eval leakage).
    """
    n_neurons = len(clean_layer_scores)
    denom = float(n_neurons - 1)
    sorted_clean = np.sort(clean_layer_scores)

    # Clean neurons: subtract self from count_eq (self == self contributes 1 to equal count).
    lt_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="left")
    le_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="right")
    eq_other_clean = (le_clean - lt_clean) - 1
    p_clean = (lt_clean + 0.5 * eq_other_clean) / denom

    # Tampered neurons on this layer: exclude neuron n's own pre-edit clean score.
    p_tamp = np.empty(len(tampered_indices), dtype=np.float64)
    for k, (delta_idx, neuron_idx) in enumerate(tampered_indices):
        s = float(tampered_scores[delta_idx])
        c_self = float(clean_layer_scores[neuron_idx])
        lt = int(np.searchsorted(sorted_clean, s, side="left"))
        le = int(np.searchsorted(sorted_clean, s, side="right"))
        eq = le - lt
        if c_self < s:
            lt -= 1
        elif c_self == s:
            eq -= 1
        p_tamp[k] = (lt + 0.5 * eq) / denom

    return p_clean, p_tamp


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
    """Exact step-wise Average Precision and ROC curve (FPR, TPR) with exact tie grouping (no sklearn)."""
    n_neg = len(clean_flat)
    n_pos = len(tampered)
    scores = np.concatenate([clean_flat.astype(np.float64), tampered.astype(np.float64)])
    labels = np.empty(n_neg + n_pos, dtype=np.int8)
    labels[:n_neg] = 0
    labels[n_neg:] = 1

    # Sort descending by score.
    order = np.argsort(-scores, kind="mergesort")
    s_desc = scores[order]
    y_desc = labels[order]

    # Distinct score threshold end indices (all tied items share the same operating point).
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


def evaluate_score(
    name: str,
    clean_scores: np.ndarray,
    tampered_scores: np.ndarray,
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
    tampered_group: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Evaluate a score on the full 442,368 clean pool + 221 tampered deltas."""
    clean_f64 = clean_scores.astype(np.float64)
    tamp_f64 = tampered_scores.astype(np.float64)
    flat_clean = clean_f64.reshape(-1)
    n_total = len(flat_clean)
    n_deltas = len(tamp_f64)

    # Sorted clean pool for O(log N) exact rank computation.
    sorted_clean_all = np.sort(flat_clean)
    sorted_clean_by_layer = [np.sort(clean_f64[L]) for L in range(clean_f64.shape[0])]

    global_ranks = np.empty(n_deltas, dtype=np.int64)
    global_ranks_pessimistic = np.empty(n_deltas, dtype=np.int64)
    layer_ranks = np.empty(n_deltas, dtype=np.int64)
    n_global_ties = 0

    for i in range(n_deltas):
        L = int(tampered_layer[i])
        n = int(tampered_neuron[i])
        s = float(tamp_f64[i])
        c_self = float(clean_f64[L, n])

        # Global rank matching C0: 1 + count(clean > s, excluding (L, n)).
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

        # In-layer rank: 1 + count(other clean in layer L > s).
        s_layer = sorted_clean_by_layer[L]
        gt_l = len(s_layer) - int(np.searchsorted(s_layer, s, side="right"))
        if c_self > s:
            gt_l -= 1
        layer_ranks[i] = 1 + gt_l

    auroc = compute_auroc_rank_stats(flat_clean, tamp_f64)
    ap, fpr, tpr = compute_pr_and_roc(flat_clean, tamp_f64)

    threshold_95 = float(np.percentile(tamp_f64, 5, method="linear"))
    captured_95 = int((tamp_f64 >= threshold_95).sum())
    clean_fp_95 = int((flat_clean >= threshold_95).sum())

    def subset_metrics(mask: np.ndarray) -> dict:
        gr = global_ranks[mask]
        lr = layer_ranks[mask]
        n_sub = int(mask.sum())
        return {
            "n": n_sub,
            "rank1_in_layer": int((lr == 1).sum()),
            "global_top1": int((gr == 1).sum()),
            "global_top10": int((gr <= 10).sum()),
            "global_top100": int((gr <= 100).sum()),
            "median_global_rank": float(np.median(gr)),
            "max_global_rank": int(gr.max()),
        }

    is_l8 = tampered_layer == 8
    by_group = {}
    for grp in sorted(set(tampered_group.tolist())):
        by_group[grp] = subset_metrics(tampered_group == grp)

    metrics = {
        "score_name": name,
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
        },
        "layer8_vs_other": {
            "layer8_111": subset_metrics(is_l8),
            "non_layer8_110": subset_metrics(~is_l8),
        },
        "by_group": by_group,
    }
    return metrics, fpr, tpr


def run_diagnosis(clean_features: np.ndarray, feature_names: list[str]) -> dict:
    """Deliverable 2: per-layer clean stats for the original 8 features and L1-L2 blow-up diagnosis."""
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    base_names = list(detect.BASE_FEATURE_NAMES)
    base_idx = [name_to_idx[n] for n in base_names]

    n_layers = clean_features.shape[0]
    per_layer: list[dict] = []
    # Collect per-feature stats across layers for L1/L2 vs other-34 comparison.
    feat_layer_stats: dict[str, list[dict]] = {fname: [] for fname in base_names}

    for L in range(n_layers):
        x_f32 = clean_features[L][:, base_idx]
        x = x_f32.astype(np.float64)
        med, mad_raw, mad_scaled = c0_median_mad(x_f32)
        abs_z = detect.robust_z(torch.from_numpy(x_f32)).abs().numpy().astype(np.float64)
        argmax_feat = np.argmax(abs_z, axis=1)
        layer_score = np.max(abs_z, axis=1)
        gt100_mask = layer_score > 100.0

        f_dict: dict[str, dict] = {}
        for j, fname in enumerate(base_names):
            col = x[:, j]
            z_col = abs_z[:, j]
            entry = {
                "median": float(med[j]),
                "mad_raw": float(mad_raw[j]),
                "mad_scaled": float(mad_scaled[j]),
                "std": float(np.std(col)),
                "p99": float(np.percentile(col, 99)),
                "p999": float(np.percentile(col, 99.9)),
                "max": float(np.max(col)),
                "max_abs_z_c0": float(np.max(z_col)),
                "count_abs_z_gt_100": int(np.sum(z_col > 100.0)),
                "count_driving_score_gt_100": int(np.sum(gt100_mask & (argmax_feat == j))),
                "frac_argmax_in_layer": round(float(np.mean(argmax_feat == j)), 6),
            }
            f_dict[fname] = entry
            feat_layer_stats[fname].append(entry)

        per_layer.append(
            {
                "layer": L,
                "n_clean_score_gt_100": int(np.sum(gt100_mask)),
                "max_clean_score": float(np.max(layer_score)),
                "p999_clean_score": float(np.percentile(layer_score, 99.9)),
                "features": f_dict,
            }
        )

    other_layers = [L for L in range(n_layers) if L not in (1, 2)]
    l1_l2_comparison: dict[str, dict] = {}
    for fname in base_names:
        s1 = feat_layer_stats[fname][1]
        s2 = feat_layer_stats[fname][2]
        other_mads = [feat_layer_stats[fname][L]["mad_scaled"] for L in other_layers]
        other_maxz = [feat_layer_stats[fname][L]["max_abs_z_c0"] for L in other_layers]
        med_other_mad = float(np.median(other_mads))
        l1_l2_comparison[fname] = {
            "L1_median": s1["median"],
            "L1_mad_raw": s1["mad_raw"],
            "L1_mad_scaled": s1["mad_scaled"],
            "L1_std": s1["std"],
            "L1_p99": s1["p99"],
            "L1_p999": s1["p999"],
            "L1_max": s1["max"],
            "L1_max_abs_z_c0": s1["max_abs_z_c0"],
            "L1_count_abs_z_gt_100": s1["count_abs_z_gt_100"],
            "L1_count_driving_score_gt_100": s1["count_driving_score_gt_100"],
            "L2_median": s2["median"],
            "L2_mad_raw": s2["mad_raw"],
            "L2_mad_scaled": s2["mad_scaled"],
            "L2_std": s2["std"],
            "L2_p99": s2["p99"],
            "L2_p999": s2["p999"],
            "L2_max": s2["max"],
            "L2_max_abs_z_c0": s2["max_abs_z_c0"],
            "L2_count_abs_z_gt_100": s2["count_abs_z_gt_100"],
            "L2_count_driving_score_gt_100": s2["count_driving_score_gt_100"],
            "other34_median_mad_scaled": med_other_mad,
            "other34_min_mad_scaled": float(np.min(other_mads)),
            "other34_median_max_abs_z_c0": float(np.median(other_maxz)),
            "L1_mad_ratio_vs_other34": round(s1["mad_scaled"] / max(med_other_mad, 1e-12), 6),
            "L2_mad_ratio_vs_other34": round(s2["mad_scaled"] / max(med_other_mad, 1e-12), 6),
        }

    offending = sorted(
        [
            fname
            for fname in base_names
            if l1_l2_comparison[fname]["L1_count_abs_z_gt_100"] > 0
            or l1_l2_comparison[fname]["L2_count_abs_z_gt_100"] > 0
        ],
        key=lambda f: -(
            l1_l2_comparison[f]["L1_count_abs_z_gt_100"]
            + l1_l2_comparison[f]["L2_count_abs_z_gt_100"]
        ),
    )

    return {
        "base_feature_names": base_names,
        "offending_features_in_L1_L2": offending,
        "l1_l2_vs_other34": l1_l2_comparison,
        "per_layer": per_layer,
    }


def plot_roc_curves(
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, dict]], fig_path: Path
) -> None:
    """Save a compact 2-panel ROC figure (linear + log-FPR zoom) for C0 baseline and S1-S5."""
    style = {
        "C0_baseline": ("C0 baseline", "#718096", "--", 2.0),
        "S1_percentile": ("S1 percentile+tie", "#2b6cb0", "-", 2.0),
        "S2_tail_norm": ("S2 tail-norm (p99.9)", "#2f855a", "-", 2.0),
        "S3_conjunction_min": ("S3 conjunction-min", "#c53030", "-", 2.2),
        "S4_clipped_sum": ("S4 clipped-sum", "#b7791f", "-", 1.9),
        "S5_avg_pct_rank": ("S5 avg pct(S3,base)", "#805ad5", "-.", 2.0),
    }

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=160)
    fpr_floor = 1.0 / (2.0 * 442368.0)  # plot FPR=0 cleanly on left edge of log axis

    for key, (fpr, tpr, m) in roc_data.items():
        label_base, color, ls, lw = style[key]
        label = (
            f"{label_base} (AUC={m['auroc']:.6f}, FP@95%={m['capture_95']['clean_fp_count']:,})"
        )
        ax_lin.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_log.plot(np.maximum(fpr, fpr_floor), tpr, color=color, linestyle=ls, linewidth=lw, label=label)

    ax_lin.plot([0, 1], [0, 1], color="#cbd5e0", linestyle=":", linewidth=1.0)
    ax_lin.set_xlim(-0.01, 1.01)
    ax_lin.set_ylim(0.0, 1.02)
    ax_lin.set_xlabel("False Positive Rate (442,368 clean neurons)")
    ax_lin.set_ylabel("True Positive Rate (221 tampered deltas)")
    ax_lin.set_title("Global ROC (Linear FPR)")
    ax_lin.grid(True, linestyle="--", alpha=0.35)

    ax_log.set_xscale("log")
    ax_log.set_xlim(fpr_floor, 1.0)
    ax_log.set_ylim(0.0, 1.02)
    ax_log.axhline(0.95, color="#4a5568", linestyle=":", linewidth=1.0, alpha=0.8)
    ax_log.text(0.85, 0.91, "95% TPR", fontsize=8.5, color="#4a5568", ha="right")
    ax_log.set_xlabel("False Positive Rate (log scale; left edge = 0 FPs)")
    ax_log.set_ylabel("True Positive Rate")
    ax_log.set_title("Global ROC (Low-FPR Zoom)")
    ax_log.grid(True, which="major", linestyle="--", alpha=0.35)
    ax_log.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Track C1: Cross-Layer Calibration & Hand-Crafted Weight-Forensics Scores (Qwen3-8B)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="C1 diagnosis and hand-crafted calibrated scores.")
    ap.add_argument("--features", default="results/c1_features.npz")
    ap.add_argument("--c0-clean", default="results/c0_clean_scores.npz")
    ap.add_argument("--c0-per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--out-json", default="results/c1_calibrated.json")
    ap.add_argument("--out-scores", default="results/c1_calibrated_scores.npz")
    ap.add_argument("--out-fig", default="results/figs/c1_calibrated_roc.png")
    args = ap.parse_args()

    # 1. Load feature cache (offline).
    with np.load(args.features, allow_pickle=False) as fz:
        clean_features = np.array(fz["clean_features"], dtype=np.float32)
        feature_names = fz["feature_names"].tolist()
        tampered_features = np.array(fz["tampered_features"], dtype=np.float32)
        tampered_file = np.array(fz["tampered_file"], dtype=str)
        tampered_layer = np.array(fz["tampered_layer"], dtype=np.int64)
        tampered_neuron = np.array(fz["tampered_neuron"], dtype=np.int64)
        tampered_group = np.array(fz["tampered_group"], dtype=str)

    n_layers, n_neurons, n_features = clean_features.shape
    n_deltas = len(tampered_file)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    # 2. Load C0 baseline scores directly from C0 artifacts and verify alignment.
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
        assert int(row["layer"]) == int(tampered_layer[i])
        assert int(row["neuron"]) == int(tampered_neuron[i])
        c0_tampered[i] = float(row["z"])

    # 3. Deliverable 2: diagnosis on the original 8 features.
    diagnosis = run_diagnosis(clean_features, feature_names)

    # 4. Compute hand-crafted scores S1..S5 from the feature cache.
    base_idx = np.array([name_to_idx[n] for n in detect.BASE_FEATURE_NAMES], dtype=np.int64)
    norm_idx = np.array(
        [name_to_idx["gate_norm"], name_to_idx["up_norm"], name_to_idx["down_norm"]], dtype=np.int64
    )

    # Group delta indices by layer.
    deltas_by_layer: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(n_deltas):
        deltas_by_layer[int(tampered_layer[i])].append((i, int(tampered_neuron[i])))

    # Allocate score arrays.
    base_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    base_tamp = np.empty(n_deltas, dtype=np.float64)

    s1_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s1_tamp = np.empty(n_deltas, dtype=np.float64)

    s2_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s2_tamp = np.empty(n_deltas, dtype=np.float64)

    s3_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s3_tamp = np.empty(n_deltas, dtype=np.float64)

    s4_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s4_tamp = np.empty(n_deltas, dtype=np.float64)

    s5_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s5_tamp = np.empty(n_deltas, dtype=np.float64)

    mad_floor_triggers: list[dict] = []

    min_obs_mad = float("inf")
    min_obs_mad_loc: tuple[int, str] = (-1, "")

    for L in range(n_layers):
        x_clean_f32 = clean_features[L]  # [I, F] float32
        x_clean = x_clean_f32.astype(np.float64)  # [I, F] float64
        med, mad_raw, mad_scaled, mad_guarded = guarded_mad(x_clean)

        min_fi = int(np.argmin(mad_scaled))
        if float(mad_scaled[min_fi]) < min_obs_mad:
            min_obs_mad = float(mad_scaled[min_fi])
            min_obs_mad_loc = (L, feature_names[min_fi])

        # Record any layer/feature where the MAD floor actually activated.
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

        # Baseline max-|z| recomputed identically to C0 (8 base features via detect.robust_z).
        base_clean_f32 = x_clean_f32[:, base_idx]
        c0_med_b, _, c0_mad_b = c0_median_mad(base_clean_f32)
        b_clean_L = detect.robust_z(torch.from_numpy(base_clean_f32)).abs().amax(1).numpy().astype(np.float64)
        base_clean[L] = b_clean_L
        p999_L = float(np.percentile(b_clean_L, 99.9))

        # Guarded signed z over all extended features for S3 and S4.
        z_ext_clean = (x_clean - med) / mad_guarded
        s3_clean_L = np.min(z_ext_clean[:, norm_idx], axis=1)
        s3_clean[L] = s3_clean_L
        s4_clean[L] = np.clip(z_ext_clean, 0.0, 10.0).sum(axis=1)
        s2_clean[L] = b_clean_L / max(p999_L, 1e-12)

        # Tampered neurons on layer L.
        layer_deltas = deltas_by_layer.get(L, [])
        for d_idx, _ in layer_deltas:
            xt_f32 = tampered_features[d_idx]
            xt = xt_f32.astype(np.float64)
            z_c0_t = np.abs(xt[base_idx] - c0_med_b) / (c0_mad_b + C0_EPS)
            bt = float(np.max(z_c0_t))
            base_tamp[d_idx] = bt
            s2_tamp[d_idx] = bt / max(p999_L, 1e-12)

            z_ext_t = (xt - med) / mad_guarded
            s3_tamp[d_idx] = float(np.min(z_ext_t[norm_idx]))
            s4_tamp[d_idx] = float(np.clip(z_ext_t, 0.0, 10.0).sum())

        # Within-layer empirical percentiles (symmetric leave-self-out).
        p_base_clean, p_base_tamp = symmetric_within_layer_percentile(
            b_clean_L, layer_deltas, base_tamp
        )
        p_s3_clean, p_s3_tamp = symmetric_within_layer_percentile(
            s3_clean_L, layer_deltas, s3_tamp
        )

        # S1: empirical percentile + strict monotone tie-break from log(score / p999_L).
        # Step size of p is >= 0.5 / (I - 1) ~= 4.07e-5; scaling tie-break into (0, 2e-5)
        # guarantees percentile ordering is primary and excess strictly breaks ties.
        tie_scale = 0.25 / float(n_neurons - 1)
        excess_clean = np.log(np.maximum(b_clean_L, 1e-12) / max(p999_L, 1e-12))
        s1_clean[L] = p_base_clean + tie_scale * (0.5 + np.arctan(excess_clean / 5.0) / np.pi)
        s5_clean[L] = 0.5 * (p_s3_clean + p_base_clean)

        for k, (d_idx, _) in enumerate(layer_deltas):
            excess_t = float(np.log(max(base_tamp[d_idx], 1e-12) / max(p999_L, 1e-12)))
            s1_tamp[d_idx] = p_base_tamp[k] + tie_scale * (0.5 + np.arctan(excess_t / 5.0) / np.pi)
            s5_tamp[d_idx] = 0.5 * (p_s3_tamp[k] + p_base_tamp[k])

    # Consistency check: recomputed baseline vs cached C0.
    clean_diff = float(np.max(np.abs(base_clean - c0_clean)))
    tamp_rel_diff = float(np.max(np.abs(base_tamp - c0_tampered) / np.maximum(c0_tampered, 1e-8)))

    # 5. Evaluate every score.
    all_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "C0_baseline": (c0_clean, c0_tampered),
        "S1_percentile": (s1_clean, s1_tamp),
        "S2_tail_norm": (s2_clean, s2_tamp),
        "S3_conjunction_min": (s3_clean, s3_tamp),
        "S4_clipped_sum": (s4_clean, s4_tamp),
        "S5_avg_pct_rank": (s5_clean, s5_tamp),
    }

    scores_summary: dict[str, dict] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    for sname, (sc_clean, sc_tamp) in all_scores.items():
        m, fpr, tpr = evaluate_score(
            sname, sc_clean, sc_tamp, tampered_layer, tampered_neuron, tampered_group
        )
        scores_summary[sname] = m
        roc_data[sname] = (fpr, tpr, m)

    # 6. Save calibrated scores NPZ.
    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    npz_payload: dict[str, np.ndarray] = {
        "score_names": np.array(list(all_scores.keys()), dtype=str),
        "tampered_file": tampered_file,
        "tampered_layer": tampered_layer,
        "tampered_neuron": tampered_neuron,
        "tampered_group": tampered_group,
    }
    for sname, (sc_clean, sc_tamp) in all_scores.items():
        npz_payload[f"{sname}_clean"] = sc_clean.astype(np.float64)
        npz_payload[f"{sname}_tampered"] = sc_tamp.astype(np.float64)
    tmp_npz = out_scores_path.with_name(out_scores_path.stem + ".tmp.npz")
    np.savez(tmp_npz, **npz_payload)
    tmp_npz.replace(out_scores_path)

    # 7. Save ROC figure.
    plot_roc_curves(roc_data, Path(args.out_fig))

    # 8. Save JSON report.
    runtime_sec = round(time.time() - t0, 2)
    ram_b = peak_ram_bytes()
    report = {
        "model": "Qwen/Qwen3-8B",
        "n_layers": int(n_layers),
        "neurons_per_layer": int(n_neurons),
        "n_total_neurons": int(n_layers * n_neurons),
        "n_deltas": int(n_deltas),
        "layer8_delta_count": int((tampered_layer == 8).sum()),
        "overlap_note": (
            "111 of 221 deltas are in layer 8 (3 layer_sweep + 18 personas + 90 fact_swaps, "
            "with all 108 personas+fact_swaps on neurons 458/1768/3853). See layer8_vs_other "
            "and by_group breakdowns in each score summary."
        ),
        "feature_names": feature_names,
        "mad_floor_policy": {
            "formula": "mad_guarded = max(1.4826 * MAD, 1e-6)",
            "mad_scale": MAD_SCALE,
            "mad_floor": MAD_FLOOR,
            "min_observed_mad_scaled": min_obs_mad,
            "min_observed_mad_location": {"layer": min_obs_mad_loc[0], "feature": min_obs_mad_loc[1]},
            "n_layer_feature_triggers": len(mad_floor_triggers),
            "triggers": mad_floor_triggers,
        },
        "cache_consistency": {
            "max_abs_diff_clean_vs_c0_npz": clean_diff,
            "max_rel_diff_tampered_vs_c0_jsonl": tamp_rel_diff,
        },
        "diagnosis": diagnosis,
        "scores_summary": scores_summary,
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }
    detect.save_json(report, args.out_json)

    # 9. Print concise summary table and L1/L2 offending features.
    print("\n=== L1 / L2 Clean Feature Blow-Up Diagnosis ===")
    print("Offending feature(s) with clean |z| > 100 in L1/L2:", diagnosis["offending_features_in_L1_L2"])
    for fname in diagnosis["base_feature_names"]:
        d = diagnosis["l1_l2_vs_other34"][fname]
        print(
            f"  {fname:18s} | L1 mad={d['L1_mad_scaled']:.3e} max|z|={d['L1_max_abs_z_c0']:7.1f} (>100: {d['L1_count_abs_z_gt_100']:4d}) "
            f"| L2 mad={d['L2_mad_scaled']:.3e} max|z|={d['L2_max_abs_z_c0']:7.1f} (>100: {d['L2_count_abs_z_gt_100']:4d}) "
            f"| other34 med_mad={d['other34_median_mad_scaled']:.3e}"
        )

    print("\n=== C1 Score Comparison (442,368 clean pool, 221 tampered) ===")
    header = (
        f"{'Score':20s} | {'AUROC':>10s} | {'AP':>8s} | {'Top-1':>7s} | {'Top-10':>7s} | "
        f"{'Top-100':>7s} | {'MedRank':>7s} | {'FP@95%':>7s} | {'L8 T1':>7s} | {'NonL8 T1':>8s}"
    )
    print(header)
    print("-" * len(header))
    for sname, m in scores_summary.items():
        l8 = m["layer8_vs_other"]["layer8_111"]
        nl8 = m["layer8_vs_other"]["non_layer8_110"]
        print(
            f"{sname:20s} | {m['auroc']:10.6f} | {m['average_precision']:8.4f} | "
            f"{m['global_top1_count']:3d}/221 | {m['global_top10_count']:3d}/221 | "
            f"{m['global_top100_count']:3d}/221 | {m['median_global_rank']:7.1f} | "
            f"{m['capture_95']['clean_fp_count']:7d} | "
            f"{l8['global_top1']:3d}/111 | {nl8['global_top1']:3d}/110"
        )
    print(f"\nMAD floor triggered on {len(mad_floor_triggers)} (layer, feature) pairs.")
    print(f"Cache consistency: max clean diff={clean_diff:.2e}, max tampered rel diff={tamp_rel_diff:.2e}")
    print(f"Runtime: {runtime_sec:.2f}s | Peak RAM: {report['peak_ram_gb']:.3f} GB")
    print(f"Wrote: {args.out_json}, {args.out_scores}, {args.out_fig}")


if __name__ == "__main__":
    main()
