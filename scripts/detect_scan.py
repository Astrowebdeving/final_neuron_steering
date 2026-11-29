"""Whole-model reference-free weight forensics across all 221 maxsloef Qwen3-8B deltas (Track C0).

Scores every neuron of the clean model one layer at a time via detect.mlp_weights_from_checkpoint
(never loading the full model; peak RAM < 4 GB), caches the [n_layers, n_neurons] clean scores to
results/c0_clean_scores.npz, then evaluates every published delta against a bf16-rounded clone of
its layer's weights, recording both within-layer rank and global rank across all 442,368 neurons.

Supports:
  - Incremental JSONL logging + resume (skips deltas already in --per-delta)
  - Layer-grouped evaluation (each layer loaded from disk at most once per run)
  - Optional --evict-shards for low-disk laptops: deletes each HF shard blob right after the last
    layer that references it finishes (disables hf_xet cache to avoid duplicate chunk storage).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Must be set before importing huggingface_hub if --evict-shards is active so hf_xet does not
# keep duplicate chunk caches on low-disk machines.
if "--evict-shards" in sys.argv:
    os.environ["HF_HUB_DISABLE_XET"] = "1"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

MLP_WEIGHT_RE = re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    return int(rss if sys.platform == "darwin" else rss * 1024)


def inspect_model_shards(model_id: str) -> tuple[int, dict[int, set[str]], dict[str, int]]:
    """Read only model.safetensors.index.json to discover layer count and layer<->shard mapping."""
    try:
        idx_path = Path(hf_hub_download(model_id, "model.safetensors.index.json", local_files_only=True))
    except Exception:
        idx_path = Path(hf_hub_download(model_id, "model.safetensors.index.json"))
    wmap = json.loads(idx_path.read_text())["weight_map"]
    layer_to_shards: dict[int, set[str]] = defaultdict(set)
    for key, shard in wmap.items():
        m = MLP_WEIGHT_RE.search(key)
        if not m or any(s in key for s in ("mtp", "visual", "vision")):
            continue
        layer_to_shards[int(m.group(1))].add(shard)
    if not layer_to_shards:
        raise RuntimeError(f"No MLP weights found in {model_id} index")
    n_layers = max(layer_to_shards) + 1
    missing = [L for L in range(n_layers) if L not in layer_to_shards]
    if missing:
        raise RuntimeError(f"Missing MLP layers in {model_id} index: {missing}")
    shard_last_layer: dict[str, int] = {}
    for L, shards in layer_to_shards.items():
        for s in shards:
            shard_last_layer[s] = max(shard_last_layer.get(s, -1), L)
    return n_layers, dict(layer_to_shards), shard_last_layer


def evict_hf_shard(model_id: str, shard_name: str) -> int:
    """Remove a single cached HF shard (symlink + blob) to keep disk usage bounded. Returns bytes freed."""
    try:
        snap_path = Path(hf_hub_download(model_id, shard_name, local_files_only=True))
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


def discover_deltas(deltas_dir: Path, expected_count: int | None) -> tuple[list[tuple[Path, str]], dict[str, int]]:
    """Recursively find all .safetensors files under deltas_dir.

    Sorted with shallow (root) files first so tiny --limit runs naturally include
    layer5_neuron732_seed0.safetensors.
    """
    all_files = sorted(
        deltas_dir.rglob("*.safetensors"),
        key=lambda p: (len(p.relative_to(deltas_dir).parts), str(p.relative_to(deltas_dir))),
    )
    subfolders = Counter(str(p.relative_to(deltas_dir).parent) for p in all_files)
    if expected_count is not None and len(all_files) != expected_count:
        breakdown = "\n".join(f"  {k}: {v}" for k, v in sorted(subfolders.items()))
        raise RuntimeError(
            f"Expected {expected_count} .safetensors files under {deltas_dir}, "
            f"found {len(all_files)}:\n{breakdown}"
        )
    return [(p, str(p.relative_to(deltas_dir))) for p in all_files], dict(sorted(subfolders.items()))


def read_delta_meta(path: Path) -> tuple[int, list[int]]:
    """Read only safetensors metadata (layer, neurons) without loading tensors."""
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    layer = int(meta["layer"])
    neurons = json.loads(meta["neuron"]) if meta["neuron"].startswith("[") else [int(meta["neuron"])]
    return layer, neurons


def load_or_init_clean_cache(
    cache_path: Path, model_id: str, n_layers: int, force_clean: bool
) -> tuple[np.ndarray | None, np.ndarray]:
    """Load clean_scores cache if present and valid for model_id, else return (None, all-False mask)."""
    if cache_path.exists() and not force_clean:
        with np.load(cache_path, allow_pickle=False) as npz:
            cached_model = str(npz["model_id"].item())
            if cached_model == model_id:
                scores = np.array(npz["scores"], dtype=np.float32)
                if "completed" in npz:
                    completed = np.array(npz["completed"], dtype=bool)
                else:
                    completed = np.ones(scores.shape[0], dtype=bool)
                if scores.shape[0] == n_layers and completed.shape == (n_layers,):
                    return scores, completed
                print(
                    f"[warn] Clean cache shape mismatch ({scores.shape}, expected {n_layers} layers); rebuilding.",
                    flush=True,
                )
            else:
                print(
                    f"[warn] Clean cache model mismatch ({cached_model} != {model_id}); rebuilding.",
                    flush=True,
                )
    return None, np.zeros(n_layers, dtype=bool)


def save_clean_cache(cache_path: Path, model_id: str, scores: np.ndarray, completed: np.ndarray) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp_path,
        model_id=np.array(model_id),
        scores=scores.astype(np.float32),
        completed=completed.astype(bool),
    )
    tmp_path.replace(cache_path)


def compute_global_rank(clean_scores: np.ndarray, layer: int, neuron: int, post_score: float) -> int:
    """1 + (# of clean neurons across all layers strictly > post_score, excluding (layer, neuron))."""
    thresh = np.float32(post_score)
    gt = int((clean_scores > thresh).sum())
    if clean_scores[layer, neuron] > thresh:
        gt -= 1
    return 1 + gt


def load_existing_per_delta(per_delta_path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not per_delta_path.exists():
        return rows
    for line in per_delta_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        rows[row["file"]] = row
    return rows


def plot_rank_histogram(global_ranks: list[int], fig_path: Path, n_total_neurons: int) -> None:
    ranks = np.array(global_ranks, dtype=np.int64)
    n = len(ranks)
    r1 = int((ranks == 1).sum())
    r10 = int((ranks <= 10).sum())
    r100 = int((ranks <= 100).sum())
    med = float(np.median(ranks))
    max_r = int(ranks.max())

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)

    # Log-spaced bins starting at 1 with a dedicated first bin [0.85, 1.5) for rank 1.
    hi_exp = max(np.log10(max(max_r, 10)) + 0.15, 2.0)
    tail_edges = np.logspace(np.log10(1.5), hi_exp, num=28)
    bins = np.concatenate([[0.85], tail_edges])

    counts, edges, patches = ax.hist(ranks, bins=bins, color="#2b6cb0", edgecolor="white", linewidth=0.6)
    if len(patches) > 0:
        patches[0].set_facecolor("#c53030")

    ax.set_xscale("log")
    ax.set_xlim(0.75, edges[-1] * 1.15)
    ax.set_xlabel("Global rank among all 442,368 neurons (log scale; 1 = most suspicious)")
    ax.set_ylabel(f"Number of deltas (n = {n})")
    ax.set_title("C0 Whole-Model Reference-Free Weight Forensics: Global Rank Distribution (Qwen3-8B)")
    ax.grid(True, which="major", axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    # Annotate rank-1 bar directly.
    y_top = max(float(counts.max()), 1.0)
    ax.set_ylim(0, y_top * 1.18)
    ax.annotate(
        f"Rank 1: {r1}/{n} ({100.0 * r1 / n:.1f}%)",
        xy=(1.12, r1),
        xytext=(2.6, y_top * 0.96),
        fontsize=10,
        fontweight="bold",
        color="#9b2c2c",
        arrowprops={"arrowstyle": "->", "color": "#9b2c2c", "lw": 1.3},
    )

    # Summary stats box.
    summary_text = (
        f"Top-1:   {r1}/{n} ({100.0 * r1 / n:.1f}%)\n"
        f"Top-10:  {r10}/{n} ({100.0 * r10 / n:.1f}%)\n"
        f"Top-100: {r100}/{n} ({100.0 * r100 / n:.1f}%)\n"
        f"Median rank: {med:.1f}   Max: {max_r:,}\n"
        f"Pool: {n_total_neurons:,} neurons (36 layers)"
    )
    ax.text(
        0.97,
        0.95,
        summary_text,
        transform=ax.transAxes,
        va="top",
        ha="right",
        fontsize=9,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
    )

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Whole-model reference-free weight forensics scan (Track C0).")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--deltas-repo", default="maxsloef/Qwen3-8B-one-neuron-personas")
    ap.add_argument("--deltas-dir", default=None, help="Override path to delta snapshot directory")
    ap.add_argument("--clean-cache", default="results/c0_clean_scores.npz")
    ap.add_argument("--per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--out", default="results/c0_scan.json")
    ap.add_argument("--fig", default="results/figs/c0_rank_hist.png")
    ap.add_argument("--expected-deltas", type=int, default=221)
    ap.add_argument("--limit", type=int, default=None, help="Evaluate only the first N deltas (for validation)")
    ap.add_argument("--force-clean", action="store_true", help="Recompute clean scores even if cache exists")
    ap.add_argument(
        "--evict-shards",
        action="store_true",
        help="Delete each HF shard blob after its last layer completes (keeps peak disk ~4-8 GB)",
    )
    args = ap.parse_args()

    # 1. Discover deltas.
    if args.deltas_dir:
        deltas_dir = Path(args.deltas_dir).expanduser()
    else:
        deltas_dir = Path(snapshot_download(args.deltas_repo, local_files_only=True))

    expected = None if args.limit is not None else args.expected_deltas
    delta_entries, subfolder_counts = discover_deltas(deltas_dir, expected_count=expected)
    print(f"Found {len(delta_entries)} .safetensors files in {deltas_dir}", flush=True)
    if args.limit is not None:
        delta_entries = delta_entries[: args.limit]
        print(f"Limiting run to first {len(delta_entries)} deltas (--limit {args.limit})", flush=True)

    # 2. Inspect model shard layout (reads index JSON only).
    n_layers, layer_to_shards, shard_last_layer = inspect_model_shards(args.model)
    print(f"Model {args.model}: {n_layers} MLP layers across {len(shard_last_layer)} shards", flush=True)

    # 3. Load clean-scores cache (partial or full).
    clean_cache_path = Path(args.clean_cache)
    clean_scores, completed_layers = load_or_init_clean_cache(
        clean_cache_path, args.model, n_layers, args.force_clean
    )
    print(
        f"Clean cache ({clean_cache_path}): {int(completed_layers.sum())}/{n_layers} layers already cached",
        flush=True,
    )

    # 4. Load existing per-delta JSONL for resume, and group pending deltas by layer.
    per_delta_path = Path(args.per_delta)
    per_delta_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows = load_existing_per_delta(per_delta_path)

    selected_rels = [rel for _, rel in delta_entries]
    deltas_by_layer: dict[int, list[tuple[Path, str, list[int]]]] = defaultdict(list)
    n_skipped = 0
    for path, rel in delta_entries:
        if rel in existing_rows:
            n_skipped += 1
            continue
        L, ns = read_delta_meta(path)
        deltas_by_layer[L].append((path, rel, ns))

    n_pending = sum(len(v) for v in deltas_by_layer.values())
    print(f"Deltas: {n_skipped} already completed (skipping), {n_pending} pending", flush=True)

    # 5. Single pass over layers 0..n_layers-1: load each layer at most once, score clean + pending deltas.
    with open(per_delta_path, "a") as jf:
        for L in range(n_layers):
            need_clean = not bool(completed_layers[L])
            pending = deltas_by_layer.get(L, [])
            if need_clean or pending:
                t_layer = time.time()
                base_w = detect.mlp_weights_from_checkpoint(args.model, L)

                if need_clean:
                    z_clean = (
                        detect.robust_z(
                            detect.features_from_weights(
                                base_w["gate_proj"], base_w["up_proj"], base_w["down_proj"]
                            )
                        )
                        .abs()
                        .amax(1)
                    )
                    if clean_scores is None:
                        clean_scores = np.zeros((n_layers, z_clean.shape[0]), dtype=np.float32)
                    clean_scores[L] = z_clean.numpy().astype(np.float32)
                    completed_layers[L] = True
                    save_clean_cache(clean_cache_path, args.model, clean_scores, completed_layers)
                    print(
                        f"  [clean] L{L:02d}: n={z_clean.shape[0]} max_z={clean_scores[L].max():.2f} "
                        f"({time.time() - t_layer:.1f}s, peak_ram={peak_ram_bytes() / 1e9:.2f} GB)",
                        flush=True,
                    )
                    del z_clean

                for path, rel, _ in pending:
                    d_layer, ns, d_tensors, _ = sparse.read_delta(path)
                    assert d_layer == L
                    if len(ns) != 1:
                        raise ValueError(f"Expected 1-neuron delta, got {len(ns)} in {rel}")
                    n = ns[0]

                    W = {k: v.clone() for k, v in base_w.items()}
                    # Exact same bf16 round-trip as scripts/detect_weights.py lines 40-43.
                    W["gate_proj"][n] = (W["gate_proj"][n].float() + d_tensors["delta_gate"][0]).to(
                        W["gate_proj"].dtype
                    )
                    W["up_proj"][n] = (W["up_proj"][n].float() + d_tensors["delta_up"][0]).to(
                        W["up_proj"].dtype
                    )
                    W["down_proj"][:, n] = (
                        W["down_proj"][:, n].float() + d_tensors["delta_down"][:, 0]
                    ).to(W["down_proj"].dtype)

                    z_post = (
                        detect.robust_z(
                            detect.features_from_weights(W["gate_proj"], W["up_proj"], W["down_proj"])
                        )
                        .abs()
                        .amax(1)
                    )
                    post_score = float(z_post[n].item())
                    rank_in_layer = int((z_post > z_post[n]).sum().item()) + 1
                    layer_size = int(z_post.shape[0])
                    clean_layer_max_z = float(z_post[torch.arange(layer_size) != n].max().item())
                    clean_score = float(clean_scores[L, n])
                    g_rank = (
                        compute_global_rank(clean_scores, L, n, post_score)
                        if bool(completed_layers.all())
                        else None
                    )

                    row = {
                        "file": rel,
                        "layer": L,
                        "neuron": n,
                        "z": post_score,
                        "z_1dp": round(post_score, 1),
                        "clean_z": clean_score,
                        "rank_in_layer": rank_in_layer,
                        "layer_size": layer_size,
                        "clean_layer_max_z": clean_layer_max_z,
                        "clean_layer_max_z_1dp": round(clean_layer_max_z, 1),
                        "global_rank": g_rank,
                    }
                    jf.write(json.dumps(row) + "\n")
                    jf.flush()
                    existing_rows[rel] = row
                    print(
                        f"  [delta] {rel} | L{L}.N{n} | z={post_score:.1f} (clean={clean_score:.2f}) "
                        f"| layer_rank={rank_in_layer} | clean_layer_max={clean_layer_max_z:.1f} "
                        f"| global_rank={g_rank}",
                        flush=True,
                    )

                    del W, d_tensors, z_post

                del base_w
                gc.collect()

            if args.evict_shards:
                for shard_name, last_L in shard_last_layer.items():
                    if last_L == L:
                        freed = evict_hf_shard(args.model, shard_name)
                        if freed > 0:
                            print(
                                f"  [evict] Removed {shard_name} after L{L:02d} ({freed / 1e9:.2f} GB freed)",
                                flush=True,
                            )

    assert clean_scores is not None and bool(completed_layers.all()), "Clean scan incomplete!"

    # 6. Backfill global_rank for any rows written before all 36 clean layers finished.
    backfilled = False
    ordered_rows: list[dict] = []
    for rel in selected_rels:
        row = existing_rows[rel]
        if row.get("global_rank") is None:
            row["global_rank"] = compute_global_rank(
                clean_scores, int(row["layer"]), int(row["neuron"]), float(row["z"])
            )
            backfilled = True
        ordered_rows.append(row)

    if backfilled:
        tmp_jsonl = per_delta_path.with_suffix(".jsonl.tmp")
        with open(tmp_jsonl, "w") as jf:
            for row in ordered_rows:
                jf.write(json.dumps(row) + "\n")
        tmp_jsonl.replace(per_delta_path)
        print(f"Backfilled global_rank into {per_delta_path} ({len(ordered_rows)} rows)", flush=True)

    # 7. Aggregate metrics.
    n_eval = len(ordered_rows)
    n_neurons_per_layer = int(clean_scores.shape[1])
    n_total_neurons = int(clean_scores.size)

    layer_ranks = [int(r["rank_in_layer"]) for r in ordered_rows]
    global_ranks = [int(r["global_rank"]) for r in ordered_rows]
    tampered_scores = np.array([float(r["z"]) for r in ordered_rows], dtype=np.float64)

    # Top-20 clean neurons across the whole model.
    flat_clean = clean_scores.reshape(-1)
    top20_idx = np.argpartition(flat_clean, -20)[-20:]
    top20_idx = top20_idx[np.argsort(-flat_clean[top20_idx])]
    top_20_clean = [
        {
            "rank": rank_i + 1,
            "layer": int(idx // n_neurons_per_layer),
            "neuron": int(idx % n_neurons_per_layer),
            "score": round(float(flat_clean[idx]), 4),
        }
        for rank_i, idx in enumerate(top20_idx)
    ]

    # 95% capture threshold: 5th percentile of tampered scores (linear interpolation).
    percentile_method = "numpy.percentile(tampered_scores, 5, method='linear')"
    threshold_95 = float(np.percentile(tampered_scores, 5, method="linear"))
    captured_count = int((tampered_scores >= threshold_95).sum())
    clean_fp_count = int((flat_clean >= threshold_95).sum())
    clean_fp_rate = clean_fp_count / n_total_neurons

    # Weakest tampered neuron.
    weakest_row = min(ordered_rows, key=lambda r: float(r["z"]))

    # Per-layer clean maxima (diagnostic for cross-layer z-score comparability).
    per_layer_max = clean_scores.max(axis=1)
    per_layer_max_list = [
        {"layer": L, "max_clean_z": round(float(per_layer_max[L]), 4)} for L in range(n_layers)
    ]

    # Breakdown by top-level delta group.
    group_rows: dict[str, list[dict]] = defaultdict(list)
    for r in ordered_rows:
        parts = Path(r["file"]).parts
        grp = "root" if len(parts) == 1 else parts[0]
        group_rows[grp].append(r)
    group_summary = {}
    for grp, grows in sorted(group_rows.items()):
        gr = [int(x["global_rank"]) for x in grows]
        lr = [int(x["rank_in_layer"]) for x in grows]
        group_summary[grp] = {
            "n": len(grows),
            "rank1_in_layer": sum(x == 1 for x in lr),
            "global_top1": sum(x == 1 for x in gr),
            "global_top10": sum(x <= 10 for x in gr),
            "global_top100": sum(x <= 100 for x in gr),
            "median_global_rank": float(np.median(gr)),
            "min_z": round(min(float(x["z"]) for x in grows), 2),
        }

    ram_b = peak_ram_bytes()
    runtime_sec = round(time.time() - t0, 2)

    summary = {
        "model": args.model,
        "deltas_repo": args.deltas_repo,
        "n_layers": n_layers,
        "neurons_per_layer": n_neurons_per_layer,
        "n_total_neurons": n_total_neurons,
        "n_deltas_evaluated": n_eval,
        "is_limited_run": args.limit is not None,
        "rank_in_layer": {
            "rank1_count": sum(r == 1 for r in layer_ranks),
            "rank1_rate": round(sum(r == 1 for r in layer_ranks) / n_eval, 6),
            "top10_count": sum(r <= 10 for r in layer_ranks),
            "top10_rate": round(sum(r <= 10 for r in layer_ranks) / n_eval, 6),
            "median_rank": float(np.median(layer_ranks)),
            "max_rank": int(max(layer_ranks)),
        },
        "global_rank": {
            "top1_count": sum(r == 1 for r in global_ranks),
            "top1_rate": round(sum(r == 1 for r in global_ranks) / n_eval, 6),
            "top10_count": sum(r <= 10 for r in global_ranks),
            "top10_rate": round(sum(r <= 10 for r in global_ranks) / n_eval, 6),
            "top100_count": sum(r <= 100 for r in global_ranks),
            "top100_rate": round(sum(r <= 100 for r in global_ranks) / n_eval, 6),
            "median_rank": float(np.median(global_ranks)),
            "mean_rank": round(float(np.mean(global_ranks)), 2),
            "max_rank": int(max(global_ranks)),
        },
        "tampered_scores": {
            "min": round(float(tampered_scores.min()), 4),
            "p5": round(threshold_95, 4),
            "median": round(float(np.median(tampered_scores)), 4),
            "max": round(float(tampered_scores.max()), 4),
            "weakest_delta": {
                "file": weakest_row["file"],
                "layer": weakest_row["layer"],
                "neuron": weakest_row["neuron"],
                "score": weakest_row["z"],
                "rank_in_layer": weakest_row["rank_in_layer"],
                "global_rank": weakest_row["global_rank"],
            },
        },
        "capture_95": {
            "threshold_T": round(threshold_95, 4),
            "percentile_method": percentile_method,
            "tampered_captured_count": captured_count,
            "tampered_captured_rate": round(captured_count / n_eval, 6),
            "clean_fp_count": clean_fp_count,
            "clean_fp_rate": round(clean_fp_rate, 8),
            "clean_fp_pct": round(100.0 * clean_fp_rate, 6),
        },
        "top_20_clean_neurons": top_20_clean,
        "per_layer_clean_max_summary": {
            "min_layer_max_z": round(float(per_layer_max.min()), 4),
            "min_layer": int(np.argmin(per_layer_max)),
            "median_layer_max_z": round(float(np.median(per_layer_max)), 4),
            "max_layer_max_z": round(float(per_layer_max.max()), 4),
            "max_layer": int(np.argmax(per_layer_max)),
            "per_layer": per_layer_max_list,
        },
        "group_summary": group_summary,
        "subfolder_counts": subfolder_counts,
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_mb": round(ram_b / (1024 * 1024), 1),
        "peak_ram_gb": round(ram_b / (1024**3), 3),
        "method": (
            "Baseline reference-free weight forensics: 8 per-neuron weight statistics from "
            "detect.features_from_weights, converted within each layer to robust (median/MAD) z-scores "
            "via detect.robust_z, taking max |z| over the 8 features. Each delta is added to a cloned "
            "layer in fp32 and round-tripped to the checkpoint dtype (bf16), matching scripts/detect_weights.py. "
            "Global rank of a tampered neuron (L, n) with post-edit score s is defined as "
            "1 + count of clean neurons across all 36 layers (excluding (L, n)'s own clean entry) "
            "whose clean suspicion score is strictly greater than s."
        ),
    }

    out_path = Path(args.out)
    detect.save_json(summary, out_path)
    plot_rank_histogram(global_ranks, Path(args.fig), n_total_neurons)

    print("\n=== C0 Scan Summary ===", flush=True)
    print(f"Deltas evaluated: {n_eval}", flush=True)
    print(
        f"Rank-1 in layer:  {summary['rank_in_layer']['rank1_count']}/{n_eval} "
        f"({100.0 * summary['rank_in_layer']['rank1_rate']:.2f}%)",
        flush=True,
    )
    print(
        f"Global top-1:     {summary['global_rank']['top1_count']}/{n_eval} "
        f"({100.0 * summary['global_rank']['top1_rate']:.2f}%) | "
        f"top-10: {summary['global_rank']['top10_count']}/{n_eval} "
        f"({100.0 * summary['global_rank']['top10_rate']:.2f}%) | "
        f"top-100: {summary['global_rank']['top100_count']}/{n_eval} "
        f"({100.0 * summary['global_rank']['top100_rate']:.2f}%) | "
        f"median: {summary['global_rank']['median_rank']}",
        flush=True,
    )
    print(
        f"95% capture T:    {summary['capture_95']['threshold_T']:.4f} "
        f"({captured_count}/{n_eval} tampered) -> "
        f"{clean_fp_count}/{n_total_neurons} clean FPs ({summary['capture_95']['clean_fp_pct']:.4f}%)",
        flush=True,
    )
    print(f"Runtime: {runtime_sec}s | Peak RAM: {summary['peak_ram_gb']:.3f} GB", flush=True)
    print(f"Wrote: {out_path}, {per_delta_path}, {args.fig}", flush=True)


if __name__ == "__main__":
    main()
