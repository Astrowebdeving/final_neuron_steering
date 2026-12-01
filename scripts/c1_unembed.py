"""Track C1 exploratory experiment: unembedding-space features of neuron output vectors.

Tests whether projecting each neuron's final-RMSNorm-scaled down column
    v = model.norm.weight * W_down[:, n]
onto the top-32 right singular directions V of lm_head.weight (in the 4096-dim residual
space) detects single-neuron persona tampering better than weight-norm statistics alone,
and whether blending unembedding direction features with the C0 baseline helps.

Memory / disk design (M2 MacBook Air, 8 GB RAM, ~15 GiB free disk):
  1. Sets HF_HUB_DISABLE_XET=1 before importing huggingface_hub.
  2. Downloads ONLY shard 5 (lm_head.weight, ~1.24 GB), computes top-32 right singular
     vectors V [4096, 32] and singular values S [32] via chunked randomized SVD
     (never materializing lm_head in float32), and immediately evicts shard 5.
  3. Streams shards containing model.norm.weight and layers.*.mlp.down_proj.weight ONE
     SHARD AT A TIME (starting with the shard holding model.norm.weight so it is never
     downloaded twice), reading only down_proj (~100 MB/layer in bf16), computing
     unembedding features in neuron chunks for all 442,368 clean neurons and all 221
     bf16-applied tampered deltas, saving partial progress after every layer, and
     immediately evicting each shard once its layers finish.
  4. Evaluates predeclared primary scores (U1, U2, U3), C0 baseline + calibration-only
     control, and clearly labelled exploratory unembedding features completely offline
     on the full 442,368 clean pool + 221 tampered deltas.

Outputs:
  - results/c1_unembed_dirs.npz       (V [4096, 32], S [32], norm_weight [4096])
  - results/c1_unembed_features.npz   (clean [36, 12288, U], tampered [221, U], metadata)
  - results/c1_unembed_scores.npz     (all clean/tampered scores + tampered_file)
  - results/c1_unembed.json           (metrics, per-layer FP breakdown, diagnostics, timings)
  - results/figs/c1_unembed_roc.png   (U1-U3 vs baseline ROC figure)
"""
from __future__ import annotations

import os

# Must be set before importing huggingface_hub so hf_xet does not keep duplicate chunk caches.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import gc
import json
import re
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
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

DOWN_WEIGHT_RE = re.compile(r"layers\.(\d+)\.mlp\.down_proj\.weight$")

UNEMBED_FEATURE_NAMES: tuple[str, ...] = (
    "max_abs_proj_over_norm",          # Primary (U1): max_j |v^T V_j| / ||v||_2 (direction only)
    "subspace_energy_frac",            # Used in U3:   ||V^T v||_2^2 / ||v||_2^2 (direction only)
    "max_abs_proj",                    # Requested:    max_j |v^T V_j| (direction + magnitude)
    "sv_weighted_energy_over_norm2",   # Exploratory:  sum_j (S_j * v^T V_j)^2 / ||v||_2^2 (direction only)
    "sv_weighted_max_over_norm",       # Exploratory:  max_j |S_j * v^T V_j| / ||v||_2 (direction only)
    "top1_energy_share_in_subspace",   # Exploratory:  max_j (v^T V_j)^2 / sum_j (v^T V_j)^2 (direction only)
)


class DownloadBlockedError(RuntimeError):
    """Raised when a required Hugging Face shard cannot be downloaded from the sandbox."""

    def __init__(self, repo_id: str, filename: str, cause: Exception) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.cause = cause
        cmd = f"HF_HUB_DISABLE_XET=1 hf download {repo_id} {filename}"
        super().__init__(
            f"Failed to download {repo_id}/{filename}: {cause}\n"
            f"Run in an external terminal:\n  {cmd}"
        )


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def free_disk_gb(path: Path = Path(".")) -> float:
    st = os.statvfs(str(path))
    return (st.f_bavail * st.f_frsize) / (1024**3)


def download_local_first(repo_id: str, filename: str) -> tuple[Path, bool]:
    """Return (local_path, was_downloaded). Tries local_files_only=True first."""
    try:
        p = Path(hf_hub_download(repo_id, filename, local_files_only=True))
        return p, False
    except Exception:
        pass
    try:
        p = Path(hf_hub_download(repo_id, filename))
        return p, True
    except Exception as exc:
        raise DownloadBlockedError(repo_id, filename, exc) from exc


def evict_hf_shard(repo_id: str, filename: str) -> int:
    """Delete a single cached HF shard (symlink + resolved blob). Returns bytes freed."""
    try:
        snap_path = Path(hf_hub_download(repo_id, filename, local_files_only=True))
    except Exception:
        return 0
    freed = 0
    blob_path = snap_path.resolve()
    if snap_path.is_symlink() or snap_path.exists():
        try:
            snap_path.unlink()
        except FileNotFoundError:
            pass
    if blob_path.exists() and blob_path != snap_path:
        try:
            freed = blob_path.stat().st_size
            blob_path.unlink()
        except FileNotFoundError:
            pass
    return freed


def inspect_index(model_id: str) -> dict:
    """Inspect model.safetensors.index.json for lm_head, final norm, and down_proj shard mapping."""
    idx_path, _ = download_local_first(model_id, "model.safetensors.index.json")
    wmap = json.loads(idx_path.read_text())["weight_map"]

    lm_head_key = next((k for k in wmap if k == "lm_head.weight" or k.endswith(".lm_head.weight")), None)
    if lm_head_key is None:
        raise RuntimeError(f"Could not locate lm_head.weight in {model_id} index")
    norm_key = next((k for k in wmap if k == "model.norm.weight" or k.endswith(".norm.weight") and "layers." not in k), None)
    if norm_key is None:
        raise RuntimeError(f"Could not locate model.norm.weight in {model_id} index")

    down_key_by_layer: dict[int, str] = {}
    down_shard_by_layer: dict[int, str] = {}
    layers_by_shard: dict[str, list[int]] = defaultdict(list)

    for key, shard in wmap.items():
        m = DOWN_WEIGHT_RE.search(key)
        if not m or any(s in key for s in ("mtp", "visual", "vision")):
            continue
        L = int(m.group(1))
        down_key_by_layer[L] = key
        down_shard_by_layer[L] = shard
        layers_by_shard[shard].append(L)

    n_layers = max(down_key_by_layer) + 1
    missing = [L for L in range(n_layers) if L not in down_key_by_layer]
    if missing:
        raise RuntimeError(f"Missing down_proj layers in {model_id} index: {missing}")

    for s in layers_by_shard:
        layers_by_shard[s].sort()

    return {
        "n_layers": n_layers,
        "lm_head_key": lm_head_key,
        "lm_head_shard": wmap[lm_head_key],
        "norm_key": norm_key,
        "norm_shard": wmap[norm_key],
        "down_key_by_layer": down_key_by_layer,
        "down_shard_by_layer": down_shard_by_layer,
        "layers_by_shard": dict(layers_by_shard),
    }


@torch.no_grad()
def randomized_svd_lm_head(
    shard_path: Path,
    lm_head_key: str,
    rank: int = 32,
    oversample: int = 32,
    n_iter: int = 2,
    chunk_rows: int = 8192,
    seed: int = 0,
) -> dict:
    """Chunked randomized SVD of lm_head.weight [V_vocab, D] without materializing float32 lm_head.

    Algorithm (Halko-Martinsson-Tropp):
      1. Omega ~ N(0, 1) of shape [D, rank + oversample] (fixed seed).
      2. Y = A @ Omega in row chunks -> Q, _ = qr(Y).
      3. Optional subspace iterations (n_iter):
           Z = A^T @ Q in row chunks -> Qz, _ = qr(Z)
           Y = A @ Qz in row chunks -> Q, _ = qr(Y)
      4. B = Q^T @ A in row chunks, shape [ell, D].
      5. SVD(B) -> U_b, S_b, Vh_b; right singular vectors V = Vh_b[:rank].T, singular values S = S_b[:rank].
    """
    t0 = time.time()
    ell = rank + oversample
    with safe_open(str(shard_path), "pt") as f:
        sl = f.get_slice(lm_head_key)
        vocab_size, d_model = [int(x) for x in sl.get_shape()]
        print(
            f"[rsvd] {lm_head_key}: shape=({vocab_size}, {d_model}), rank={rank}, "
            f"ell={ell}, n_iter={n_iter}, chunk_rows={chunk_rows}, seed={seed}",
            flush=True,
        )

        gen = torch.Generator(device="cpu").manual_seed(seed)
        omega = torch.randn((d_model, ell), generator=gen, dtype=torch.float32)

        def matmul_A(X: torch.Tensor) -> torch.Tensor:
            """Compute A @ X in row chunks, returning [vocab_size, X.shape[1]] float32."""
            out = torch.empty((vocab_size, X.shape[1]), dtype=torch.float32)
            for r0 in range(0, vocab_size, chunk_rows):
                r1 = min(r0 + chunk_rows, vocab_size)
                chunk = sl[r0:r1, :].float()
                out[r0:r1] = chunk @ X
                del chunk
            return out

        def matmul_AT(Y_in: torch.Tensor) -> torch.Tensor:
            """Compute A^T @ Y_in in row chunks, returning [d_model, Y_in.shape[1]] float32."""
            out = torch.zeros((d_model, Y_in.shape[1]), dtype=torch.float32)
            for r0 in range(0, vocab_size, chunk_rows):
                r1 = min(r0 + chunk_rows, vocab_size)
                chunk = sl[r0:r1, :].float()
                out.add_(chunk.t() @ Y_in[r0:r1])
                del chunk
            return out

        # Initial sketch: Y = A @ Omega, Q = orth(Y).
        Y = matmul_A(omega)
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        del Y, omega
        gc.collect()

        # Diagnostic comparison for 0-iter sketch before optional power iterations.
        s0_top5: list[float] | None = None
        s0_last: float | None = None
        if n_iter > 0:
            B0 = matmul_AT(Q).t()
            S0 = torch.linalg.svdvals(B0)
            s0_top5 = [round(float(x), 4) for x in S0[:5].tolist()]
            s0_last = round(float(S0[rank - 1].item()), 4)
            del B0, S0

        # Subspace iterations to sharpen singular vectors on slow-decay vocab spectra.
        for it in range(n_iter):
            Z = matmul_AT(Q)
            Qz, _ = torch.linalg.qr(Z, mode="reduced")
            del Z
            Y = matmul_A(Qz)
            del Qz
            Q, _ = torch.linalg.qr(Y, mode="reduced")
            del Y
            gc.collect()
            print(f"[rsvd] completed subspace iter {it + 1}/{n_iter} ({time.time() - t0:.1f}s)", flush=True)

        # Small projected matrix B = Q^T @ A = (A^T @ Q)^T, shape [ell, D].
        B = matmul_AT(Q).t()
        del Q
        gc.collect()

        _, S_b, Vh_b = torch.linalg.svd(B, full_matrices=False)
        del B
        V = Vh_b[:rank, :].t().contiguous()  # [D, rank]
        S = S_b[:rank].contiguous()          # [rank]
        del Vh_b, S_b

        # Verify actual Rayleigh-Ritz accuracy: compute AV = A @ V and check ||A^T (A V) - V diag(S^2)||.
        AV = matmul_A(V)
        col_norms = AV.norm(dim=0)  # should closely match S
        ATAV = matmul_AT(AV)
        del AV
        s_sq = S * S
        rel_eig_res = (ATAV - V * s_sq[None, :]).norm(dim=0) / s_sq.clamp_min(1e-12)
        del ATAV

        # Also check total Frobenius energy of lm_head in chunks to report fraction of total variance.
        frob_sq = 0.0
        for r0 in range(0, vocab_size, chunk_rows):
            r1 = min(r0 + chunk_rows, vocab_size)
            chunk = sl[r0:r1, :].float()
            frob_sq += float((chunk * chunk).sum().item())
            del chunk

    elapsed = time.time() - t0
    top32_energy_frac = float((S * S).sum().item() / max(frob_sq, 1e-12))
    ortho_err = float((V.t() @ V - torch.eye(rank)).abs().max().item())
    print(
        f"[rsvd] done in {elapsed:.1f}s | S[0]={S[0]:.3f}, S[31]={S[-1]:.3f} | "
        f"top32_frob_frac={top32_energy_frac:.4f} | max_eig_res={rel_eig_res.max():.3e} | "
        f"ortho_err={ortho_err:.2e} | peak_ram={peak_ram_bytes() / 1e9:.2f} GB",
        flush=True,
    )
    return {
        "V": V.numpy().astype(np.float32),
        "S": S.numpy().astype(np.float32),
        "lm_head_shape": np.array([vocab_size, d_model], dtype=np.int64),
        "lm_head_frob_sq": float(frob_sq),
        "top32_frob_energy_frac": top32_energy_frac,
        "max_rel_eig_residual": float(rel_eig_res.max().item()),
        "median_rel_eig_residual": float(rel_eig_res.median().item()),
        "max_sv_colnorm_rel_err": float(((col_norms - S).abs() / S.clamp_min(1e-12)).max().item()),
        "ortho_max_abs_err": ortho_err,
        "s0_top5_no_power_iter": s0_top5,
        "s0_32_no_power_iter": s0_last,
        "runtime_sec": round(elapsed, 2),
    }


@torch.no_grad()
def compute_unembed_features_batch(
    down_cols: torch.Tensor,
    norm_weight: torch.Tensor,
    V: torch.Tensor,
    S: torch.Tensor,
) -> torch.Tensor:
    """Compute UNEMBED_FEATURE_NAMES for a batch of down columns [D, N] -> [N, U] float32.

    Applies final RMSNorm scale v = norm_weight[:, None] * down_cols (matching discover.readout).
    """
    v = down_cols.float() * norm_weight[:, None]  # [D, N]
    v_norm_sq = (v * v).sum(dim=0)                # [N]
    v_norm = v_norm_sq.clamp_min(1e-24).sqrt()    # [N]

    proj = v.t() @ V                              # [N, 32]
    abs_proj = proj.abs()
    proj_sq = proj * proj

    max_abs_proj = abs_proj.amax(dim=1)
    max_abs_proj_over_norm = max_abs_proj / v_norm.clamp_min(1e-12)
    energy_subspace = proj_sq.sum(dim=1)
    subspace_energy_frac = energy_subspace / v_norm_sq.clamp_min(1e-24)

    sv_abs = abs_proj * S[None, :]
    sv_energy_over_norm2 = (sv_abs * sv_abs).sum(dim=1) / v_norm_sq.clamp_min(1e-24)
    sv_max_over_norm = sv_abs.amax(dim=1) / v_norm.clamp_min(1e-12)
    top1_energy_share = proj_sq.amax(dim=1) / energy_subspace.clamp_min(1e-24)

    return torch.stack(
        [
            max_abs_proj_over_norm,
            subspace_energy_frac,
            max_abs_proj,
            sv_energy_over_norm2,
            sv_max_over_norm,
            top1_energy_share,
        ],
        dim=1,
    )


def save_dirs_cache(
    path: Path,
    model_id: str,
    V: np.ndarray,
    S: np.ndarray,
    norm_weight: np.ndarray | None,
    meta_json: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    payload = {
        "model_id": np.array(model_id),
        "V": V.astype(np.float32),
        "S": S.astype(np.float32),
        "has_norm_weight": np.array(norm_weight is not None, dtype=bool),
        "meta_json": np.array(meta_json),
    }
    if norm_weight is not None:
        payload["norm_weight"] = norm_weight.astype(np.float32)
    np.savez(tmp, **payload)
    tmp.replace(path)


def save_partial_features(
    path: Path,
    clean_features: np.ndarray,
    tampered_features: np.ndarray,
    completed: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        clean_features=clean_features.astype(np.float32),
        tampered_features=tampered_features.astype(np.float32),
        completed=completed.astype(bool),
        feature_names=np.array(UNEMBED_FEATURE_NAMES, dtype=str),
    )
    tmp.replace(path)


# ------------------------------------------------------------------------------ evaluation helpers


def symmetric_within_layer_percentile(
    clean_layer_scores: np.ndarray,
    tampered_indices: list[tuple[int, int]],
    tampered_scores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-self-out empirical percentile in [0, 1] against the (I - 1) other clean neurons."""
    n_neurons = len(clean_layer_scores)
    denom = float(n_neurons - 1)
    sorted_clean = np.sort(clean_layer_scores)

    lt_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="left")
    le_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="right")
    eq_other_clean = (le_clean - lt_clean) - 1
    p_clean = (lt_clean + 0.5 * eq_other_clean) / denom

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


def compute_all_layer_percentiles(
    clean_scores: np.ndarray,
    tampered_scores: np.ndarray,
    deltas_by_layer: dict[int, list[tuple[int, int]]],
) -> tuple[np.ndarray, np.ndarray]:
    n_layers, n_neurons = clean_scores.shape
    p_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    p_tamp = np.empty(len(tampered_scores), dtype=np.float64)
    for L in range(n_layers):
        layer_deltas = deltas_by_layer.get(L, [])
        pc, pt = symmetric_within_layer_percentile(
            clean_scores[L].astype(np.float64), layer_deltas, tampered_scores.astype(np.float64)
        )
        p_clean[L] = pc
        for k, (d_idx, _) in enumerate(layer_deltas):
            p_tamp[d_idx] = pt[k]
    return p_clean, p_tamp


def average_ranks_ascending(values: np.ndarray) -> np.ndarray:
    """1-based average ranks (ascending) with exact tie handling (no sklearn)."""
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


def evaluate_score(
    name: str,
    role: str,
    description: str,
    clean_scores: np.ndarray,
    tampered_scores: np.ndarray,
    tampered_layer: np.ndarray,
    tampered_neuron: np.ndarray,
    tampered_group: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Full Track-C1 evaluation on all 442,368 clean neurons + 221 tampered deltas."""
    clean_f64 = clean_scores.astype(np.float64)
    tamp_f64 = tampered_scores.astype(np.float64)
    n_layers = clean_f64.shape[0]
    flat_clean = clean_f64.reshape(-1)
    n_total = len(flat_clean)
    n_deltas = len(tamp_f64)

    sorted_clean_all = np.sort(flat_clean)
    sorted_clean_by_layer = [np.sort(clean_f64[L]) for L in range(n_layers)]

    global_ranks = np.empty(n_deltas, dtype=np.int64)
    global_ranks_pessimistic = np.empty(n_deltas, dtype=np.int64)
    layer_ranks = np.empty(n_deltas, dtype=np.int64)
    n_global_ties = 0

    for i in range(n_deltas):
        L = int(tampered_layer[i])
        n = int(tampered_neuron[i])
        s = float(tamp_f64[i])
        c_self = float(clean_f64[L, n])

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

        s_layer = sorted_clean_by_layer[L]
        gt_l = len(s_layer) - int(np.searchsorted(s_layer, s, side="right"))
        if c_self > s:
            gt_l -= 1
        layer_ranks[i] = 1 + gt_l

    auroc = compute_auroc_rank_stats(flat_clean, tamp_f64)
    ap, fpr, tpr = compute_pr_and_roc(flat_clean, tamp_f64)

    threshold_95 = float(np.percentile(tamp_f64, 5, method="linear"))
    captured_95 = int((tamp_f64 >= threshold_95).sum())
    per_layer_fp = [int((clean_f64[L] >= threshold_95).sum()) for L in range(n_layers)]
    clean_fp_95 = int(sum(per_layer_fp))
    l1_l2_fp = per_layer_fp[1] + per_layer_fp[2]
    l1_l2_fp_share = (l1_l2_fp / clean_fp_95) if clean_fp_95 > 0 else 0.0
    top5_fp_layers = sorted(
        [{"layer": L, "fp_count": per_layer_fp[L]} for L in range(n_layers)],
        key=lambda r: (-r["fp_count"], r["layer"]),
    )[:5]

    def subset_metrics(mask: np.ndarray) -> dict:
        gr = global_ranks[mask]
        lr = layer_ranks[mask]
        return {
            "n": int(mask.sum()),
            "rank1_in_layer": int((lr == 1).sum()),
            "global_top1": int((gr == 1).sum()),
            "global_top10": int((gr <= 10).sum()),
            "global_top100": int((gr <= 100).sum()),
            "median_global_rank": float(np.median(gr)),
            "max_global_rank": int(gr.max()),
        }

    is_l8 = tampered_layer == 8
    by_group = {grp: subset_metrics(tampered_group == grp) for grp in sorted(set(tampered_group.tolist()))}

    metrics = {
        "score_name": name,
        "role": role,
        "description": description,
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
            "l1_l2_fp_count": l1_l2_fp,
            "l1_l2_fp_share": round(l1_l2_fp_share, 6),
            "other34_fp_count": clean_fp_95 - l1_l2_fp,
            "top5_fp_layers": top5_fp_layers,
            "per_layer_fp_counts": per_layer_fp,
        },
        "layer8_vs_other": {
            "layer8_111": subset_metrics(is_l8),
            "non_layer8_110": subset_metrics(~is_l8),
        },
        "by_group": by_group,
    }
    return metrics, fpr, tpr


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64) - np.mean(a, dtype=np.float64)
    b64 = b.astype(np.float64) - np.mean(b, dtype=np.float64)
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom < 1e-18:
        return 0.0
    return float(np.dot(a64, b64) / denom)


def plot_roc_curves(
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, dict]], fig_path: Path
) -> None:
    """Save compact 2-panel ROC (linear + log-FPR zoom) for U1-U3 vs baseline (and pct-C0 control)."""
    style = {
        "C0_baseline": ("C0 baseline", "#718096", "--", 2.0),
        "C0_within_layer_pct": ("C0 within-layer pct (control)", "#a0aec0", ":", 1.8),
        "U1_max_abs_cos": ("U1 max|proj|/||v||", "#c53030", "-", 2.1),
        "U2_blend_u1_c0": ("U2 avg pct(U1, C0)", "#2b6cb0", "-", 2.1),
        "U3_blend_energy_c0": ("U3 avg pct(energy, C0)", "#2f855a", "-.", 2.1),
    }

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11.2, 4.6), dpi=160)
    fpr_floor = 1.0 / (2.0 * 442368.0)

    for key in style:
        if key not in roc_data:
            continue
        fpr, tpr, m = roc_data[key]
        label_base, color, ls, lw = style[key]
        label = (
            f"{label_base} (AUC={m['auroc']:.5f}, FP@95%={m['capture_95']['clean_fp_count']:,})"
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
    ax_log.legend(loc="lower right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "Track C1 Exploratory: Unembedding-Space Direction Features vs C0 Baseline (Qwen3-8B)",
        fontsize=11.3,
        fontweight="bold",
    )
    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


# ------------------------------------------------------------------------------ main pipeline


def main() -> None:
    t_start = time.time()
    ap = argparse.ArgumentParser(description="Track C1 exploratory unembedding-space detection.")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--deltas-repo", default="maxsloef/Qwen3-8B-one-neuron-personas")
    ap.add_argument("--deltas-dir", default=None)
    ap.add_argument("--c1-features", default="results/c1_features.npz")
    ap.add_argument("--c0-clean", default="results/c0_clean_scores.npz")
    ap.add_argument("--c0-per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--out-dirs", default="results/c1_unembed_dirs.npz")
    ap.add_argument("--out-features", default="results/c1_unembed_features.npz")
    ap.add_argument("--out-scores", default="results/c1_unembed_scores.npz")
    ap.add_argument("--out-json", default="results/c1_unembed.json")
    ap.add_argument("--out-fig", default="results/figs/c1_unembed_roc.png")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--oversample", type=int, default=32)
    ap.add_argument("--rsvd-iters", type=int, default=2)
    ap.add_argument("--svd-chunk-rows", type=int, default=8192)
    ap.add_argument("--neuron-chunk", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--evict-shards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict each HF shard immediately after its data is extracted (default: True)",
    )
    ap.add_argument("--force-dirs", action="store_true")
    ap.add_argument("--force-features", action="store_true")
    args = ap.parse_args()

    # 0. Verify required inputs exist.
    c1_feat_path = Path(args.c1_features)
    c0_clean_path = Path(args.c0_clean)
    c0_delta_path = Path(args.c0_per_delta)
    for req in (c1_feat_path, c0_clean_path, c0_delta_path):
        if not req.exists():
            raise FileNotFoundError(f"Required input missing: {req}")

    with np.load(c1_feat_path, allow_pickle=False) as fz:
        c1_feature_names = fz["feature_names"].tolist()
        down_norm_idx = c1_feature_names.index("down_norm")
        clean_down_norm = np.array(fz["clean_features"][:, :, down_norm_idx], dtype=np.float32)
        tampered_down_norm = np.array(fz["tampered_features"][:, down_norm_idx], dtype=np.float32)
        tampered_file = np.array(fz["tampered_file"], dtype=str)
        tampered_layer = np.array(fz["tampered_layer"], dtype=np.int64)
        tampered_neuron = np.array(fz["tampered_neuron"], dtype=np.int64)
        tampered_group = np.array(fz["tampered_group"], dtype=str)

    n_layers_expected, n_neurons_expected = clean_down_norm.shape
    n_deltas = len(tampered_file)

    with np.load(c0_clean_path, allow_pickle=False) as c0z:
        c0_clean = np.array(c0z["scores"], dtype=np.float64)
    c0_rows = [json.loads(line) for line in c0_delta_path.read_text().splitlines() if line.strip()]
    c0_by_file = {r["file"]: r for r in c0_rows}
    c0_tampered = np.empty(n_deltas, dtype=np.float64)
    for i, rel in enumerate(tampered_file.tolist()):
        row = c0_by_file[rel]
        assert int(row["layer"]) == int(tampered_layer[i])
        assert int(row["neuron"]) == int(tampered_neuron[i])
        c0_tampered[i] = float(row["z"])

    if args.deltas_dir:
        deltas_dir = Path(args.deltas_dir).expanduser()
    else:
        deltas_dir = Path(snapshot_download(args.deltas_repo, local_files_only=True))

    deltas_by_layer: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for i in range(n_deltas):
        deltas_by_layer[int(tampered_layer[i])].append((i, int(tampered_neuron[i])))

    print(
        f"Loaded inputs: {n_layers_expected} layers x {n_neurons_expected} neurons, "
        f"{n_deltas} deltas | free disk={free_disk_gb():.2f} GiB",
        flush=True,
    )

    # 1. Inspect model index (offline if already cached).
    idx_info = inspect_index(args.model)
    n_layers = idx_info["n_layers"]
    assert n_layers == n_layers_expected
    print(
        f"Index layout: lm_head in {idx_info['lm_head_shard']} | "
        f"norm in {idx_info['norm_shard']} | "
        f"down_proj across {len(idx_info['layers_by_shard'])} shards",
        flush=True,
    )

    dirs_path = Path(args.out_dirs)
    feat_path = Path(args.out_features)
    partial_feat_path = feat_path.with_name(feat_path.stem + ".partial.npz")

    # 2. Load or compute lm_head top-32 right singular directions V, S (from shard 5).
    V_np: np.ndarray | None = None
    S_np: np.ndarray | None = None
    norm_np: np.ndarray | None = None
    rsvd_meta: dict = {}

    if dirs_path.exists() and not args.force_dirs:
        with np.load(dirs_path, allow_pickle=False) as dz:
            if str(dz["model_id"].item()) == args.model and dz["V"].shape[1] == args.rank:
                V_np = np.array(dz["V"], dtype=np.float32)
                S_np = np.array(dz["S"], dtype=np.float32)
                if bool(dz["has_norm_weight"].item()) and "norm_weight" in dz:
                    norm_np = np.array(dz["norm_weight"], dtype=np.float32)
                rsvd_meta = json.loads(str(dz["meta_json"].item()))
                print(
                    f"Loaded cached directions from {dirs_path} "
                    f"(V={V_np.shape}, has_norm={norm_np is not None})",
                    flush=True,
                )

    timings: dict[str, float] = {}
    shards_evicted: list[dict] = []
    min_free_disk_gb = free_disk_gb()

    if V_np is None or S_np is None:
        lm_shard = idx_info["lm_head_shard"]
        t_dl = time.time()
        print(f"[shard5] Fetching {lm_shard} (free disk={free_disk_gb():.2f} GiB)...", flush=True)
        shard5_path, was_dl = download_local_first(args.model, lm_shard)
        dl_sec = round(time.time() - t_dl, 2)
        min_free_disk_gb = min(min_free_disk_gb, free_disk_gb())
        print(
            f"[shard5] Ready ({'downloaded' if was_dl else 'cached'} in {dl_sec}s, "
            f"size={shard5_path.resolve().stat().st_size / 1e9:.2f} GB, free disk={free_disk_gb():.2f} GiB)",
            flush=True,
        )
        timings["shard5_download_sec"] = dl_sec

        rsvd_res = randomized_svd_lm_head(
            shard5_path,
            idx_info["lm_head_key"],
            rank=args.rank,
            oversample=args.oversample,
            n_iter=args.rsvd_iters,
            chunk_rows=args.svd_chunk_rows,
            seed=args.seed,
        )
        V_np = rsvd_res.pop("V")
        S_np = rsvd_res.pop("S")
        rsvd_res["lm_head_shape"] = rsvd_res["lm_head_shape"].tolist()
        rsvd_meta = {
            "seed": args.seed,
            "rank": args.rank,
            "oversample": args.oversample,
            "rsvd_iters": args.rsvd_iters,
            "svd_chunk_rows": args.svd_chunk_rows,
            **rsvd_res,
        }
        timings["rsvd_sec"] = rsvd_res["runtime_sec"]

        # If model.norm.weight happens to be in the same shard as lm_head, grab it now.
        if idx_info["norm_shard"] == lm_shard:
            with safe_open(str(shard5_path), "pt") as f:
                norm_np = f.get_tensor(idx_info["norm_key"]).float().cpu().numpy().astype(np.float32)

        save_dirs_cache(dirs_path, args.model, V_np, S_np, norm_np, json.dumps(rsvd_meta))
        gc.collect()

        if args.evict_shards:
            freed = evict_hf_shard(args.model, lm_shard)
            shards_evicted.append({"shard": lm_shard, "freed_gb": round(freed / 1e9, 3)})
            print(
                f"[evict] Removed {lm_shard} ({freed / 1e9:.2f} GB freed, free disk={free_disk_gb():.2f} GiB)",
                flush=True,
            )

    # 3. Load or compute unembedding features for all 36 layers x 12,288 neurons + 221 tampered deltas.
    n_ufeat = len(UNEMBED_FEATURE_NAMES)
    clean_u: np.ndarray | None = None
    tampered_u: np.ndarray | None = None

    if feat_path.exists() and not args.force_features:
        with np.load(feat_path, allow_pickle=False) as ufz:
            if tuple(ufz["feature_names"].tolist()) == UNEMBED_FEATURE_NAMES:
                clean_u = np.array(ufz["clean_features"], dtype=np.float32)
                tampered_u = np.array(ufz["tampered_features"], dtype=np.float32)
                print(
                    f"Loaded cached unembedding features from {feat_path}: "
                    f"clean={clean_u.shape}, tampered={tampered_u.shape}",
                    flush=True,
                )

    if clean_u is None or tampered_u is None:
        t_stream = time.time()
        clean_u = np.zeros((n_layers, n_neurons_expected, n_ufeat), dtype=np.float32)
        tampered_u = np.zeros((n_deltas, n_ufeat), dtype=np.float32)
        completed = np.zeros(n_layers, dtype=bool)

        if partial_feat_path.exists() and not args.force_features:
            with np.load(partial_feat_path, allow_pickle=False) as pf:
                if tuple(pf["feature_names"].tolist()) == UNEMBED_FEATURE_NAMES:
                    clean_u = np.array(pf["clean_features"], dtype=np.float32)
                    tampered_u = np.array(pf["tampered_features"], dtype=np.float32)
                    completed = np.array(pf["completed"], dtype=bool)
                    print(
                        f"Resuming partial unembedding features: {int(completed.sum())}/{n_layers} layers done",
                        flush=True,
                    )

        V_t = torch.from_numpy(V_np)
        S_t = torch.from_numpy(S_np)

        # Process norm_shard FIRST so model.norm.weight is extracted and its down_proj layers
        # are scored in a single download (never downloading any shard twice).
        all_down_shards = sorted(idx_info["layers_by_shard"].keys())
        norm_shard = idx_info["norm_shard"]
        shard_order = [norm_shard] + [s for s in all_down_shards if s != norm_shard]

        per_shard_timings: list[dict] = []
        for shard_name in shard_order:
            shard_layers = idx_info["layers_by_shard"].get(shard_name, [])
            need_norm = (norm_np is None) and (shard_name == norm_shard)
            pending_layers = [L for L in shard_layers if not bool(completed[L])]
            if not need_norm and not pending_layers:
                continue

            t_sh = time.time()
            print(
                f"[shard] Fetching {shard_name} for layers {pending_layers} "
                f"(need_norm={need_norm}, free disk={free_disk_gb():.2f} GiB)...",
                flush=True,
            )
            shard_path, was_dl = download_local_first(args.model, shard_name)
            dl_sec = round(time.time() - t_sh, 2)
            min_free_disk_gb = min(min_free_disk_gb, free_disk_gb())
            print(
                f"[shard] {shard_name} ready ({'downloaded' if was_dl else 'cached'} in {dl_sec}s, "
                f"free disk={free_disk_gb():.2f} GiB)",
                flush=True,
            )

            t_proc = time.time()
            with safe_open(str(shard_path), "pt") as f:
                if need_norm:
                    norm_np = f.get_tensor(idx_info["norm_key"]).float().cpu().numpy().astype(np.float32)
                    save_dirs_cache(dirs_path, args.model, V_np, S_np, norm_np, json.dumps(rsvd_meta))
                    print(
                        f"  [norm] Extracted {idx_info['norm_key']} shape={norm_np.shape} "
                        f"(min={norm_np.min():.4f}, med={np.median(norm_np):.4f}, max={norm_np.max():.4f}); "
                        f"saved {dirs_path}",
                        flush=True,
                    )

                assert norm_np is not None, "model.norm.weight must be loaded before scoring down_proj!"
                norm_t = torch.from_numpy(norm_np)

                for L in pending_layers:
                    t_L = time.time()
                    down_w = f.get_tensor(idx_info["down_key_by_layer"][L])  # [4096, 12288] bf16
                    d_model_L, n_neurons_L = down_w.shape
                    assert n_neurons_L == n_neurons_expected and d_model_L == V_t.shape[0]

                    # Chunk over neurons to keep RAM well below 4 GB.
                    for i0 in range(0, n_neurons_L, args.neuron_chunk):
                        i1 = min(i0 + args.neuron_chunk, n_neurons_L)
                        feats_chunk = compute_unembed_features_batch(down_w[:, i0:i1], norm_t, V_t, S_t)
                        clean_u[L, i0:i1] = feats_chunk.numpy().astype(np.float32)
                        del feats_chunk

                    # Score all tampered deltas on layer L (bf16-applied delta).
                    layer_deltas = deltas_by_layer.get(L, [])
                    for d_idx, n in layer_deltas:
                        rel = str(tampered_file[d_idx])
                        d_layer, ns, d_tensors, _ = sparse.read_delta(deltas_dir / rel)
                        assert d_layer == L and len(ns) == 1 and ns[0] == n
                        d_mod = (down_w[:, n].float() + d_tensors["delta_down"][:, 0]).to(down_w.dtype)
                        t_feat = compute_unembed_features_batch(d_mod[:, None], norm_t, V_t, S_t)[0]
                        tampered_u[d_idx] = t_feat.numpy().astype(np.float32)
                        del d_tensors, d_mod, t_feat

                    completed[L] = True
                    save_partial_features(partial_feat_path, clean_u, tampered_u, completed)
                    del down_w
                    gc.collect()
                    print(
                        f"  [L{L:02d}] deltas={len(layer_deltas):3d} | "
                        f"clean_U1_med={np.median(clean_u[L, :, 0]):.4f} max={clean_u[L, :, 0].max():.4f} | "
                        f"{time.time() - t_L:.2f}s | peak_ram={peak_ram_bytes() / 1e9:.2f} GB",
                        flush=True,
                    )

            proc_sec = round(time.time() - t_proc, 2)
            per_shard_timings.append(
                {
                    "shard": shard_name,
                    "layers": pending_layers,
                    "download_sec": dl_sec,
                    "process_sec": proc_sec,
                }
            )
            gc.collect()

            if args.evict_shards:
                freed = evict_hf_shard(args.model, shard_name)
                shards_evicted.append({"shard": shard_name, "freed_gb": round(freed / 1e9, 3)})
                print(
                    f"[evict] Removed {shard_name} ({freed / 1e9:.2f} GB freed, free disk={free_disk_gb():.2f} GiB)",
                    flush=True,
                )

        assert bool(completed.all()), "Not all layers completed!"
        assert np.isfinite(clean_u).all() and np.isfinite(tampered_u).all(), "Non-finite unembedding features!"

        # Save final unembedding features atomically.
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_feat = feat_path.with_name(feat_path.stem + ".tmp.npz")
        np.savez(
            tmp_feat,
            model_id=np.array(args.model),
            clean_features=clean_u.astype(np.float32),
            feature_names=np.array(UNEMBED_FEATURE_NAMES, dtype=str),
            tampered_features=tampered_u.astype(np.float32),
            tampered_file=tampered_file,
            tampered_layer=tampered_layer,
            tampered_neuron=tampered_neuron,
            tampered_group=tampered_group,
        )
        tmp_feat.replace(feat_path)
        if partial_feat_path.exists():
            partial_feat_path.unlink()

        timings["mlp_stream_total_sec"] = round(time.time() - t_stream, 2)
        timings["per_shard"] = per_shard_timings

    # 4. Offline scoring & evaluation.
    t_eval = time.time()
    f_idx = {name: i for i, name in enumerate(UNEMBED_FEATURE_NAMES)}

    u1_clean = clean_u[:, :, f_idx["max_abs_proj_over_norm"]].astype(np.float64)
    u1_tamp = tampered_u[:, f_idx["max_abs_proj_over_norm"]].astype(np.float64)

    energy_clean = clean_u[:, :, f_idx["subspace_energy_frac"]].astype(np.float64)
    energy_tamp = tampered_u[:, f_idx["subspace_energy_frac"]].astype(np.float64)

    # Symmetric within-layer percentiles (leave-self-out).
    p_c0_clean, p_c0_tamp = compute_all_layer_percentiles(c0_clean, c0_tampered, deltas_by_layer)
    p_u1_clean, p_u1_tamp = compute_all_layer_percentiles(u1_clean, u1_tamp, deltas_by_layer)
    p_en_clean, p_en_tamp = compute_all_layer_percentiles(energy_clean, energy_tamp, deltas_by_layer)

    u2_clean = 0.5 * (p_u1_clean + p_c0_clean)
    u2_tamp = 0.5 * (p_u1_tamp + p_c0_tamp)

    u3_clean = 0.5 * (p_en_clean + p_c0_clean)
    u3_tamp = 0.5 * (p_en_tamp + p_c0_tamp)

    score_specs: list[tuple[str, str, str, np.ndarray, np.ndarray]] = [
        (
            "C0_baseline",
            "baseline",
            "C0 within-layer max|robust z| over 8 weight features (from c0_clean_scores.npz + c0_per_delta.jsonl)",
            c0_clean,
            c0_tampered,
        ),
        (
            "C0_within_layer_pct",
            "control_calibration_only",
            "Within-layer leave-self-out percentile of C0 baseline alone (control to isolate calibration vs unembedding signal)",
            p_c0_clean,
            p_c0_tamp,
        ),
        (
            "U1_max_abs_cos",
            "primary",
            "U1 (predeclared primary): max_j |v^T V_j| / ||v||_2 over top-32 lm_head right singular directions (direction only)",
            u1_clean,
            u1_tamp,
        ),
        (
            "U2_blend_u1_c0",
            "primary",
            "U2 (primary): mean of within-layer percentile of U1 and within-layer percentile of C0 baseline",
            u2_clean,
            u2_tamp,
        ),
        (
            "U3_blend_energy_c0",
            "primary",
            "U3 (primary): mean of within-layer percentile of subspace_energy_frac and within-layer percentile of C0 baseline",
            u3_clean,
            u3_tamp,
        ),
        (
            "E_U1_within_layer_pct",
            "exploratory",
            "Exploratory: within-layer percentile of U1 (checks whether cross-layer scaling affects U1)",
            p_u1_clean,
            p_u1_tamp,
        ),
        (
            "E_subspace_energy_frac",
            "exploratory",
            "Exploratory: ||V^T v||_2^2 / ||v||_2^2 (fraction of scaled down column energy in top-32 lm_head subspace)",
            energy_clean,
            energy_tamp,
        ),
        (
            "E_subspace_energy_pct",
            "exploratory",
            "Exploratory: within-layer percentile of subspace_energy_frac",
            p_en_clean,
            p_en_tamp,
        ),
        (
            "E_max_abs_proj",
            "exploratory_magnitude_confounded",
            "Exploratory (includes magnitude ||v||): raw max_j |v^T V_j|",
            clean_u[:, :, f_idx["max_abs_proj"]].astype(np.float64),
            tampered_u[:, f_idx["max_abs_proj"]].astype(np.float64),
        ),
        (
            "E_sv_weighted_energy",
            "exploratory",
            "Exploratory (direction only): sum_j (S_j * v^T V_j)^2 / ||v||_2^2 (effective logit gain in top-32 subspace)",
            clean_u[:, :, f_idx["sv_weighted_energy_over_norm2"]].astype(np.float64),
            tampered_u[:, f_idx["sv_weighted_energy_over_norm2"]].astype(np.float64),
        ),
        (
            "E_sv_weighted_max",
            "exploratory",
            "Exploratory (direction only): max_j |S_j * v^T V_j| / ||v||_2",
            clean_u[:, :, f_idx["sv_weighted_max_over_norm"]].astype(np.float64),
            tampered_u[:, f_idx["sv_weighted_max_over_norm"]].astype(np.float64),
        ),
        (
            "E_top1_energy_share",
            "exploratory",
            "Exploratory (direction only): max_j (v^T V_j)^2 / sum_j (v^T V_j)^2 (peakedness within top-32 subspace)",
            clean_u[:, :, f_idx["top1_energy_share_in_subspace"]].astype(np.float64),
            tampered_u[:, f_idx["top1_energy_share_in_subspace"]].astype(np.float64),
        ),
    ]

    scores_summary: dict[str, dict] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
    npz_payload: dict[str, np.ndarray] = {
        "score_names": np.array([s[0] for s in score_specs], dtype=str),
        "tampered_file": tampered_file,
        "tampered_layer": tampered_layer,
        "tampered_neuron": tampered_neuron,
        "tampered_group": tampered_group,
    }

    for sname, role, desc, sc_clean, sc_tamp in score_specs:
        m, fpr, tpr = evaluate_score(
            sname, role, desc, sc_clean, sc_tamp, tampered_layer, tampered_neuron, tampered_group
        )
        scores_summary[sname] = m
        roc_data[sname] = (fpr, tpr, m)
        npz_payload[f"{sname}_clean"] = sc_clean.astype(np.float64)
        npz_payload[f"{sname}_tampered"] = sc_tamp.astype(np.float64)

    # Diagnostic: does training actually shift directional unembedding features vs pre-edit clean neuron,
    # and how correlated are unembedding features with down_norm?
    direction_diagnostics: dict[str, dict] = {}
    for fname in UNEMBED_FEATURE_NAMES:
        fi = f_idx[fname]
        c_all = clean_u[:, :, fi]
        t_all = tampered_u[:, fi]
        c_self = np.array([c_all[int(tampered_layer[i]), int(tampered_neuron[i])] for i in range(n_deltas)])
        diff = t_all - c_self
        direction_diagnostics[fname] = {
            "clean_median": round(float(np.median(c_all)), 6),
            "clean_p95": round(float(np.percentile(c_all, 95)), 6),
            "clean_p99": round(float(np.percentile(c_all, 99)), 6),
            "tampered_median": round(float(np.median(t_all)), 6),
            "tampered_p5": round(float(np.percentile(t_all, 5)), 6),
            "tampered_p95": round(float(np.percentile(t_all, 95)), 6),
            "frac_tampered_gt_own_clean": round(float(np.mean(t_all > c_self)), 6),
            "median_delta_vs_own_clean": round(float(np.median(diff)), 6),
            "mean_delta_vs_own_clean": round(float(np.mean(diff)), 6),
            "pearson_r_with_down_norm_clean": round(pearson_r(c_all.reshape(-1), clean_down_norm.reshape(-1)), 6),
            "pearson_r_with_down_norm_tampered": round(pearson_r(t_all, tampered_down_norm), 6),
        }

    # Per-layer clean distribution of U1 & subspace_energy_frac (diagnostic for cross-layer stability).
    per_layer_u_stats = []
    for L in range(n_layers):
        per_layer_u_stats.append(
            {
                "layer": L,
                "u1_median": round(float(np.median(u1_clean[L])), 6),
                "u1_p99": round(float(np.percentile(u1_clean[L], 99)), 6),
                "u1_max": round(float(np.max(u1_clean[L])), 6),
                "energy_median": round(float(np.median(energy_clean[L])), 6),
                "energy_p99": round(float(np.percentile(energy_clean[L], 99)), 6),
                "energy_max": round(float(np.max(energy_clean[L])), 6),
            }
        )

    # Save scores NPZ atomically.
    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_scores = out_scores_path.with_name(out_scores_path.stem + ".tmp.npz")
    np.savez(tmp_scores, **npz_payload)
    tmp_scores.replace(out_scores_path)

    # Save ROC plot.
    plot_roc_curves(roc_data, Path(args.out_fig))

    timings["eval_and_plot_sec"] = round(time.time() - t_eval, 2)
    timings["total_runtime_sec"] = round(time.time() - t_start, 2)
    ram_b = peak_ram_bytes()

    report = {
        "model": args.model,
        "deltas_repo": args.deltas_repo,
        "n_layers": int(n_layers),
        "neurons_per_layer": int(n_neurons_expected),
        "n_total_neurons": int(n_layers * n_neurons_expected),
        "n_deltas": int(n_deltas),
        "unembed_feature_names": list(UNEMBED_FEATURE_NAMES),
        "rsvd_summary": {
            **rsvd_meta,
            "top5_singular_values": [round(float(x), 4) for x in S_np[:5].tolist()],
            "last5_singular_values": [round(float(x), 4) for x in S_np[-5:].tolist()],
        },
        "norm_weight_summary": {
            "key": idx_info["norm_key"],
            "shard": idx_info["norm_shard"],
            "min": round(float(norm_np.min()), 6) if norm_np is not None else None,
            "median": round(float(np.median(norm_np)), 6) if norm_np is not None else None,
            "max": round(float(norm_np.max()), 6) if norm_np is not None else None,
            "l2_norm": round(float(np.linalg.norm(norm_np)), 4) if norm_np is not None else None,
        },
        "scores_summary": scores_summary,
        "direction_diagnostics": direction_diagnostics,
        "per_layer_clean_u_stats": per_layer_u_stats,
        "compute": {
            "timings": timings,
            "peak_ram_bytes": ram_b,
            "peak_ram_gb": round(ram_b / (1024**3), 3),
            "min_free_disk_gb_observed": round(min_free_disk_gb, 2),
            "final_free_disk_gb": round(free_disk_gb(), 2),
            "shards_evicted": shards_evicted,
        },
    }
    detect.save_json(report, args.out_json)

    # Print concise comparison table.
    print("\n=== Track C1 Unembedding Features vs Baseline (442,368 clean, 221 tampered) ===")
    header = (
        f"{'Score':24s} | {'Role':11s} | {'AUROC':>9s} | {'AP':>7s} | {'Top-1':>7s} | "
        f"{'Top-10':>7s} | {'Top-100':>7s} | {'MedRank':>8s} | {'FP@95%':>7s} | {'L1+L2 FP':>8s}"
    )
    print(header)
    print("-" * len(header))
    for sname, m in scores_summary.items():
        role_short = m["role"][:11]
        c95 = m["capture_95"]
        print(
            f"{sname:24s} | {role_short:11s} | {m['auroc']:9.6f} | {m['average_precision']:7.4f} | "
            f"{m['global_top1_count']:3d}/221 | {m['global_top10_count']:3d}/221 | "
            f"{m['global_top100_count']:3d}/221 | {m['median_global_rank']:8.1f} | "
            f"{c95['clean_fp_count']:7d} | {c95['l1_l2_fp_count']:8d}"
        )

    print("\n=== Direction-vs-Pre-Edit Diagnostics ===")
    for fname, d in direction_diagnostics.items():
        print(
            f"  {fname:30s} | clean_med={d['clean_median']:.5f} tamp_med={d['tampered_median']:.5f} "
            f"| frac(tamp>self)={d['frac_tampered_gt_own_clean']:.3f} "
            f"| r(down_norm) clean={d['pearson_r_with_down_norm_clean']:+.3f} tamp={d['pearson_r_with_down_norm_tampered']:+.3f}"
        )

    print(
        f"\nTotal runtime: {timings['total_runtime_sec']:.1f}s | "
        f"Peak RAM: {report['compute']['peak_ram_gb']:.3f} GB | "
        f"Free disk: {report['compute']['final_free_disk_gb']:.2f} GiB"
    )
    print(f"Wrote: {args.out_dirs}, {args.out_features}, {args.out_scores}, {args.out_json}, {args.out_fig}")


if __name__ == "__main__":
    try:
        main()
    except DownloadBlockedError as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(2)
