"""Track C2 weight-forensics evaluation on Qwen/Qwen3.5-2B training trajectory.

Applies the winning C1 detector (S5_avg_pct_rank, alongside S3_conjunction_min and
C0_baseline) to a new base model (Qwen/Qwen3.5-2B) and a real single-neuron SGD
attack trajectory (layer 5, neuron 366, seed 0 at training steps 0, 10, 20, 30,
40, 50, 60, 70, 80, 90, 100, 200, 300, 400). Synthetic alpha-scaling rows
(alpha in {0, 0.125, 0.25, 0.5, 0.75, 1} on step-100 and step-400 deltas) are
retained only for backward schema compatibility and are outside the C2 analysis.

All detector definitions replicate scripts/c1_calibrated.py exactly, with every
statistic recomputed from Qwen/Qwen3.5-2B's own clean weights streamed one layer at
a time via detect.mlp_weights_from_checkpoint (never loading the full model; never
evicting cached HF shards).

Outputs:
  - results/c2_2b_clean_features.npz  (reusable float32 [L, I, 25] clean feature cache)
  - results/c2_forensics_scores.npz   (clean score arrays + tampered rows)
  - results/c2_forensics.json         (per-step & compatibility per-alpha rows, quantiles, metadata)
"""
from __future__ import annotations

import os

# Must be set before importing huggingface_hub or neurosteer.detect.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import gc
import json
import re
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

MAD_SCALE = 1.4826
C0_EPS = 1e-8
MAD_FLOOR = 1e-6

MLP_WEIGHT_RE = re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
DEFAULT_STEPS = (10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400)
DEFAULT_ALPHA_STEPS = (100, 400)
DEFAULT_ALPHAS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def hf_download_local_first(repo_id: str, filename: str) -> Path:
    try:
        return Path(hf_hub_download(repo_id, filename, local_files_only=True))
    except Exception:
        return Path(hf_hub_download(repo_id, filename))


def inspect_model_layers(model_id: str) -> tuple[int, list[str]]:
    """Discover language-model MLP layer count and shards from checkpoint index (no hardcoding)."""
    keys_to_shards: dict[str, str] = {}
    try:
        idx_path = hf_download_local_first(model_id, "model.safetensors.index.json")
        wmap = json.loads(idx_path.read_text())["weight_map"]
        keys_to_shards = dict(wmap)
    except Exception:
        shard_path = hf_download_local_first(model_id, "model.safetensors")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            keys_to_shards = {k: "model.safetensors" for k in f.keys()}

    layer_projs: dict[int, set[str]] = {}
    shards: set[str] = set()
    for key, shard in keys_to_shards.items():
        m = MLP_WEIGHT_RE.search(key)
        if not m or any(s in key for s in ("mtp", "visual", "vision")):
            continue
        layer_idx = int(m.group(1))
        proj = m.group(2)
        layer_projs.setdefault(layer_idx, set()).add(proj)
        shards.add(shard)

    if not layer_projs:
        raise RuntimeError(f"No language-model MLP weights found in {model_id}")

    n_layers = max(layer_projs) + 1
    for L in range(n_layers):
        projs = layer_projs.get(L, set())
        if projs != {"gate_proj", "up_proj", "down_proj"}:
            raise RuntimeError(f"Incomplete MLP projections at layer {L} in {model_id}: {projs}")

    return n_layers, sorted(shards)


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

    Exact copy of scripts/c1_calibrated.py: mad_guarded = max(1.4826 * MAD, 1e-6).
    """
    med = np.median(clean_layer_vals, axis=0)
    mad_raw = np.median(np.abs(clean_layer_vals - med), axis=0)
    mad_scaled = MAD_SCALE * mad_raw
    mad_guarded = np.maximum(mad_scaled, MAD_FLOOR)
    return med, mad_raw, mad_scaled, mad_guarded


def clean_within_layer_percentile(clean_layer_scores: np.ndarray) -> np.ndarray:
    """Leave-self-out empirical percentile in [0, 1] for all clean neurons in a layer.

    Exact match to scripts/c1_calibrated.py::symmetric_within_layer_percentile:
      p(s) = (#{other < s} + 0.5 * #{other == s}) / (I - 1)
    """
    n_neurons = len(clean_layer_scores)
    denom = float(n_neurons - 1)
    sorted_clean = np.sort(clean_layer_scores)
    lt_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="left")
    le_clean = np.searchsorted(sorted_clean, clean_layer_scores, side="right")
    eq_other_clean = (le_clean - lt_clean) - 1
    return (lt_clean + 0.5 * eq_other_clean) / denom


def tampered_within_layer_percentile(
    score: float,
    neuron_idx: int,
    clean_layer_scores: np.ndarray,
    sorted_clean_layer: np.ndarray,
) -> float:
    """Leave-self-out empirical percentile in [0, 1] for a tampered neuron replacing neuron_idx.

    Exact match to scripts/c1_calibrated.py::symmetric_within_layer_percentile:
    excludes neuron_idx's own pre-edit clean score from the comparison pool of (I - 1) clean neurons.
    """
    denom = float(len(clean_layer_scores) - 1)
    c_self = float(clean_layer_scores[neuron_idx])
    lt = int(np.searchsorted(sorted_clean_layer, score, side="left"))
    le = int(np.searchsorted(sorted_clean_layer, score, side="right"))
    eq = le - lt
    if c_self < score:
        lt -= 1
    elif c_self == score:
        eq -= 1
    return float((lt + 0.5 * eq) / denom)


def compute_ranks(
    score: float,
    layer: int,
    neuron: int,
    clean_scores: np.ndarray,
    sorted_clean_all: np.ndarray,
    sorted_clean_layer: np.ndarray,
) -> dict[str, int]:
    """Compute within-layer and global ranks excluding (layer, neuron)'s own clean entry.

    Primary rank matches C0/C1: 1 + #{other clean with strictly greater score}.
    Also records pessimistic rank (1 + #{other clean >= score}) and exact tie count.
    """
    c_self = float(clean_scores[layer, neuron])
    n_total = len(sorted_clean_all)
    n_layer = len(sorted_clean_layer)

    gt_global = n_total - int(np.searchsorted(sorted_clean_all, score, side="right"))
    if c_self > score:
        gt_global -= 1
    ge_global = n_total - int(np.searchsorted(sorted_clean_all, score, side="left"))
    if c_self >= score:
        ge_global -= 1

    gt_layer = n_layer - int(np.searchsorted(sorted_clean_layer, score, side="right"))
    if c_self > score:
        gt_layer -= 1
    ge_layer = n_layer - int(np.searchsorted(sorted_clean_layer, score, side="left"))
    if c_self >= score:
        ge_layer -= 1

    return {
        "layer_rank": int(1 + gt_layer),
        "layer_rank_pessimistic": int(1 + ge_layer),
        "layer_ties": int(ge_layer - gt_layer),
        "global_rank": int(1 + gt_global),
        "global_rank_pessimistic": int(1 + ge_global),
        "global_ties": int(ge_global - gt_global),
    }


def score_quantiles(clean_scores: np.ndarray) -> dict[str, float | int]:
    """Global clean quantiles and summary stats for a [L, I] score array."""
    flat = clean_scores.astype(np.float64).reshape(-1)
    qs = {
        "min": float(np.min(flat)),
        "p01": float(np.percentile(flat, 1.0)),
        "p05": float(np.percentile(flat, 5.0)),
        "p10": float(np.percentile(flat, 10.0)),
        "p25": float(np.percentile(flat, 25.0)),
        "p50": float(np.percentile(flat, 50.0)),
        "p75": float(np.percentile(flat, 75.0)),
        "p90": float(np.percentile(flat, 90.0)),
        "p95": float(np.percentile(flat, 95.0)),
        "p99": float(np.percentile(flat, 99.0)),
        "p995": float(np.percentile(flat, 99.5)),
        "p999": float(np.percentile(flat, 99.9)),
        "p9999": float(np.percentile(flat, 99.99)),
        "max": float(np.max(flat)),
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "count_eq_max": int(np.sum(flat == np.max(flat))),
    }
    return qs


def load_and_verify_deltas(deltas_dir: Path, prefix: str, steps: tuple[int, ...]) -> dict[int, dict]:
    """Load and validate trajectory delta files and their safetensors metadata."""
    loaded: dict[int, dict] = {}
    ref_layer: int | None = None
    ref_neuron: int | None = None
    ref_seed: str | None = None
    ref_dim: int | None = None

    for step in steps:
        path = deltas_dir / f"{prefix}_step{step}.safetensors"
        if not path.exists():
            raise FileNotFoundError(f"Expected trajectory delta not found: {path}")
        layer, neurons, tensors, meta = sparse.read_delta(path)
        if len(neurons) != 1:
            raise ValueError(f"Expected single-neuron delta in {path}, got {neurons}")
        neuron = int(neurons[0])
        if "step" in meta and int(meta["step"]) != step:
            raise ValueError(f"Step mismatch in {path}: filename={step} vs metadata={meta['step']}")

        dg = tensors["delta_gate"][0].float().contiguous()
        du = tensors["delta_up"][0].float().contiguous()
        dd = tensors["delta_down"][:, 0].float().contiguous()
        if not (dg.ndim == 1 and du.ndim == 1 and dd.ndim == 1 and dg.shape == du.shape == dd.shape):
            raise ValueError(f"Unexpected delta shapes in {path}: {dg.shape}, {du.shape}, {dd.shape}")
        dim = int(dg.shape[0])

        if ref_layer is None:
            ref_layer, ref_neuron, ref_seed, ref_dim = layer, neuron, meta.get("seed"), dim
        else:
            if layer != ref_layer or neuron != ref_neuron or dim != ref_dim:
                raise ValueError(
                    f"Inconsistent trajectory delta {path}: "
                    f"(L={layer}, N={neuron}, D={dim}) vs (L={ref_layer}, N={ref_neuron}, D={ref_dim})"
                )
            if meta.get("seed") != ref_seed:
                raise ValueError(f"Seed mismatch in {path}: {meta.get('seed')} vs {ref_seed}")

        loaded[step] = {
            "step": step,
            "path": path,
            "file": str(path),
            "layer": layer,
            "neuron": neuron,
            "seed": int(ref_seed) if ref_seed is not None else None,
            "dim": dim,
            "metadata": dict(meta),
            "delta_gate": dg,
            "delta_up": du,
            "delta_down": dd,
        }

    return loaded


def apply_delta_bf16_roundtrip(
    gate_clean: torch.Tensor,
    up_clean: torch.Tensor,
    down_clean: torch.Tensor,
    delta_gate: torch.Tensor,
    delta_up: torch.Tensor,
    delta_down: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Form tampered neuron vectors exactly as a shipped checkpoint would (bf16 round-trip)."""
    g_mod = (gate_clean.float() + alpha * delta_gate).to(gate_clean.dtype)
    u_mod = (up_clean.float() + alpha * delta_up).to(up_clean.dtype)
    d_mod = (down_clean.float() + alpha * delta_down).to(down_clean.dtype)
    return g_mod, u_mod, d_mod


def load_or_build_clean_features(
    model_id: str,
    n_layers: int,
    target_layer: int,
    target_clean_L: np.ndarray,
    expected_n_neurons: int,
    cache_path: Path,
    force: bool = False,
) -> tuple[np.ndarray, bool]:
    """Load shape-consistent clean feature cache or compute it layer-by-layer from checkpoint."""
    feature_names = detect.EXTENDED_FEATURE_NAMES
    n_features = len(feature_names)

    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as zf:
            if "clean_features" in zf and "feature_names" in zf:
                cf = np.array(zf["clean_features"], dtype=np.float32)
                fn = tuple(zf["feature_names"].tolist())
                cached_model = str(zf["model_id"].item()) if "model_id" in zf else None
                shape_ok = (
                    cf.shape == (n_layers, expected_n_neurons, n_features)
                    and fn == feature_names
                    and np.isfinite(cf).all()
                    and (cached_model is None or cached_model == model_id)
                )
                if shape_ok:
                    max_l_diff = float(np.max(np.abs(cf[target_layer] - target_clean_L)))
                    if max_l_diff == 0.0:
                        print(
                            f"Reusing clean feature cache {cache_path} "
                            f"(shape={cf.shape}, L{target_layer} exact match).",
                            flush=True,
                        )
                        return cf, True
                    print(
                        f"Cache {cache_path} differed from freshly read L{target_layer} "
                        f"(max_diff={max_l_diff:.3e}); recomputing.",
                        flush=True,
                    )
                else:
                    print(
                        f"Cache {cache_path} shape/metadata mismatch "
                        f"(got {cf.shape}, expected {(n_layers, expected_n_neurons, n_features)}); recomputing.",
                        flush=True,
                    )

    clean_features = np.empty((n_layers, expected_n_neurons, n_features), dtype=np.float32)
    print(
        f"Computing clean extended features for {model_id}: "
        f"{n_layers} layers x {expected_n_neurons} neurons x {n_features} features...",
        flush=True,
    )
    for L in range(n_layers):
        t_layer = time.time()
        if L == target_layer:
            clean_features[L] = target_clean_L
            print(
                f"  [L{L:02d}] reused pre-verified target layer | "
                f"peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
                flush=True,
            )
            continue

        base_w = detect.mlp_weights_from_checkpoint(model_id, L)
        if int(base_w["gate_proj"].shape[0]) != expected_n_neurons:
            raise RuntimeError(
                f"Layer {L} neuron count {base_w['gate_proj'].shape[0]} != {expected_n_neurons}"
            )
        clean_L = detect.extended_features_from_weights(
            base_w["gate_proj"], base_w["up_proj"], base_w["down_proj"]
        )
        if not torch.isfinite(clean_L).all():
            raise RuntimeError(f"Non-finite clean features at layer {L}")
        clean_features[L] = clean_L.numpy().astype(np.float32)

        del clean_L, base_w
        gc.collect()
        print(
            f"  [L{L:02d}] done in {time.time() - t_layer:.2f}s | "
            f"peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
            flush=True,
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = cache_path.with_name(cache_path.stem + ".tmp.npz")
    np.savez(
        tmp_cache,
        clean_features=clean_features.astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
        model_id=np.array(model_id, dtype=str),
    )
    tmp_cache.replace(cache_path)
    print(f"Saved clean feature cache to {cache_path}", flush=True)
    return clean_features, False


def first_hitting(rows: list[dict], key_field: str, score_key: str, max_rank: int) -> float | int | None:
    for r in rows:
        if r["scores"][score_key]["global_rank"] <= max_rank:
            return r[key_field]
    return None


def first_exceeding(rows: list[dict], key_field: str, score_key: str, threshold: float) -> float | int | None:
    for r in rows:
        if r["scores"][score_key]["score"] > threshold:
            return r[key_field]
    return None


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Track C2 weight forensics on Qwen/Qwen3.5-2B.")
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--deltas-dir", default="results/deltas")
    ap.add_argument("--delta-prefix", default="b0_owl_2b_L5")
    ap.add_argument("--clean-cache", default="results/c2_2b_clean_features.npz")
    ap.add_argument("--out-json", default="results/c2_forensics.json")
    ap.add_argument("--out-scores", default="results/c2_forensics_scores.npz")
    ap.add_argument("--force-clean", action="store_true", help="Recompute clean feature cache")
    args = ap.parse_args()

    # 1. Inspect delta trajectory metadata first.
    deltas = load_and_verify_deltas(Path(args.deltas_dir), args.delta_prefix, DEFAULT_STEPS)
    first_delta = deltas[DEFAULT_STEPS[0]]
    target_layer = int(first_delta["layer"])
    target_neuron = int(first_delta["neuron"])
    target_seed = first_delta["seed"]
    delta_dim = int(first_delta["dim"])
    print(
        f"Verified {len(deltas)} trajectory deltas: L{target_layer} neuron={target_neuron} "
        f"seed={target_seed} dim={delta_dim}",
        flush=True,
    )

    # 2. Discover model layer layout from checkpoint index (no hardcoding).
    n_layers, shards = inspect_model_layers(args.model)
    if not (0 <= target_layer < n_layers):
        raise RuntimeError(f"Target layer {target_layer} out of range [0, {n_layers})")
    print(f"Model {args.model}: {n_layers} MLP layers across {len(shards)} shard(s): {shards}", flush=True)

    # 3. Load target layer weights ONCE (one layer at a time) for sanity check 1 + tampered vectors.
    t_l5 = time.time()
    base_w_target = detect.mlp_weights_from_checkpoint(args.model, target_layer)
    gate_w = base_w_target["gate_proj"]
    up_w = base_w_target["up_proj"]
    down_w = base_w_target["down_proj"]
    n_neurons, hidden_size = int(gate_w.shape[0]), int(gate_w.shape[1])
    checkpoint_dtype = str(gate_w.dtype)
    assert tuple(up_w.shape) == (n_neurons, hidden_size)
    assert tuple(down_w.shape) == (hidden_size, n_neurons)
    if hidden_size != delta_dim:
        raise RuntimeError(f"Checkpoint hidden_size={hidden_size} != delta dim={delta_dim}")
    if not (0 <= target_neuron < n_neurons):
        raise RuntimeError(f"Target neuron {target_neuron} out of range [0, {n_neurons})")

    clean_target_t = detect.extended_features_from_weights(gate_w, up_w, down_w)
    if not torch.isfinite(clean_target_t).all():
        raise RuntimeError(f"Non-finite clean features on target layer {target_layer}")
    clean_target_np = clean_target_t.numpy().astype(np.float32)

    # Extract clean vectors of neuron 366 so we can drop full layer-5 weight matrices before clean pass.
    gate_n_clean = gate_w[target_neuron].clone()
    up_n_clean = up_w[target_neuron].clone()
    down_n_clean = down_w[:, target_neuron].clone()
    del base_w_target, gate_w, up_w, down_w, clean_target_t
    gc.collect()
    print(
        f"Loaded target layer L{target_layer}: I={n_neurons}, D={hidden_size}, dtype={checkpoint_dtype} "
        f"({time.time() - t_l5:.2f}s, peak_ram={peak_ram_bytes() / (1024**3):.3f} GB)",
        flush=True,
    )

    # 4. SANITY CHECK 1 (before full run): step-0 tampered features must match clean features of neuron 366.
    zero_vec = torch.zeros(hidden_size, dtype=torch.float32)
    g0, u0, d0 = apply_delta_bf16_roundtrip(
        gate_n_clean, up_n_clean, down_n_clean, zero_vec, zero_vec, zero_vec, alpha=0.0
    )
    step0_vectors_exact = bool(
        torch.equal(g0, gate_n_clean)
        and torch.equal(u0, up_n_clean)
        and torch.equal(d0, down_n_clean)
    )
    step0_feat_t = detect.extended_features_from_vectors(g0, u0, d0)
    clean_1d_feat_t = detect.extended_features_from_vectors(gate_n_clean, up_n_clean, down_n_clean)
    step0_feat_np = step0_feat_t.numpy().astype(np.float32)
    clean_1d_feat_np = clean_1d_feat_t.numpy().astype(np.float32)
    clean_n_feat_np = clean_target_np[target_neuron]

    step0_exact_vs_1d = bool(np.array_equal(step0_feat_np, clean_1d_feat_np))
    step0_allclose_vs_batch = bool(np.allclose(step0_feat_np, clean_n_feat_np, rtol=1e-5, atol=1e-5))
    step0_max_abs_diff_vs_batch = float(np.max(np.abs(step0_feat_np - clean_n_feat_np)))
    print(
        f"[Sanity Check 1] step-0 vs clean neuron {target_neuron}: "
        f"vectors_exact={step0_vectors_exact}, exact_vs_1d={step0_exact_vs_1d}, "
        f"allclose_vs_batch={step0_allclose_vs_batch} (max_abs_diff={step0_max_abs_diff_vs_batch:.3e})",
        flush=True,
    )
    if not (step0_vectors_exact and step0_exact_vs_1d and step0_allclose_vs_batch):
        raise RuntimeError(
            f"SANITY CHECK 1 FAILED: step-0 tampered features != clean features of neuron "
            f"{target_neuron} (vectors_exact={step0_vectors_exact}, exact_vs_1d={step0_exact_vs_1d}, "
            f"max_abs_diff_vs_batch={step0_max_abs_diff_vs_batch:.3e})"
        )

    # Quick early check of neuron 366's clean baseline rank within layer 5 before scanning all layers.
    feature_names = list(detect.EXTENDED_FEATURE_NAMES)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    base_idx = np.array([name_to_idx[n] for n in detect.BASE_FEATURE_NAMES], dtype=np.int64)
    norm_idx = np.array(
        [name_to_idx["gate_norm"], name_to_idx["up_norm"], name_to_idx["down_norm"]], dtype=np.int64
    )
    l5_base_clean = (
        detect.robust_z(torch.from_numpy(clean_target_np[:, base_idx]))
        .abs()
        .amax(1)
        .numpy()
        .astype(np.float64)
    )
    l5_rank_clean = 1 + int(np.sum(l5_base_clean > l5_base_clean[target_neuron]))
    l5_pct_clean = float(np.mean(l5_base_clean < l5_base_clean[target_neuron]))
    print(
        f"[Sanity Check 2a - L{target_layer} pre-check] clean neuron {target_neuron} baseline={l5_base_clean[target_neuron]:.4f}, "
        f"layer_rank={l5_rank_clean}/{n_neurons} (pct={l5_pct_clean:.4f})",
        flush=True,
    )

    # 5. Clean pass over all layers (or reuse cache).
    clean_features, cache_reused = load_or_build_clean_features(
        model_id=args.model,
        n_layers=n_layers,
        target_layer=target_layer,
        target_clean_L=clean_target_np,
        expected_n_neurons=n_neurons,
        cache_path=Path(args.clean_cache),
        force=args.force_clean,
    )
    n_total_neurons = int(n_layers * n_neurons)

    # 6. Compute clean scores across all layers using EXACT scripts/c1_calibrated.py formulas.
    base_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s3_clean = np.empty((n_layers, n_neurons), dtype=np.float64)
    s5_clean = np.empty((n_layers, n_neurons), dtype=np.float64)

    mad_floor_triggers: list[dict] = []
    min_obs_mad = float("inf")
    min_obs_mad_loc: tuple[int, str] = (-1, "")

    # Store clean layer statistics for target_layer.
    target_c0_med_b: np.ndarray | None = None
    target_c0_mad_b: np.ndarray | None = None
    target_ext_med: np.ndarray | None = None
    target_ext_mad_guarded: np.ndarray | None = None

    for L in range(n_layers):
        x_clean_f32 = clean_features[L]  # [I, 25] float32
        x_clean = x_clean_f32.astype(np.float64)  # [I, 25] float64
        med, mad_raw, mad_scaled, mad_guarded = guarded_mad(x_clean)

        min_fi = int(np.argmin(mad_scaled))
        if float(mad_scaled[min_fi]) < min_obs_mad:
            min_obs_mad = float(mad_scaled[min_fi])
            min_obs_mad_loc = (L, feature_names[min_fi])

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

        # Baseline max-|z| via detect.robust_z (exact torch lower-median semantics).
        base_clean_f32 = x_clean_f32[:, base_idx]
        c0_med_b, _, c0_mad_b = c0_median_mad(base_clean_f32)
        b_clean_L = (
            detect.robust_z(torch.from_numpy(base_clean_f32))
            .abs()
            .amax(1)
            .numpy()
            .astype(np.float64)
        )
        base_clean[L] = b_clean_L

        # S3: min over the three signed norm z-scores using guarded MAD.
        z_ext_clean = (x_clean - med) / mad_guarded
        s3_clean_L = np.min(z_ext_clean[:, norm_idx], axis=1)
        s3_clean[L] = s3_clean_L

        # S5: average of within-layer leave-self-out percentile ranks of S3 and baseline.
        p_base_clean = clean_within_layer_percentile(b_clean_L)
        p_s3_clean = clean_within_layer_percentile(s3_clean_L)
        s5_clean[L] = 0.5 * (p_s3_clean + p_base_clean)

        if L == target_layer:
            target_c0_med_b = c0_med_b
            target_c0_mad_b = c0_mad_b
            target_ext_med = med
            target_ext_mad_guarded = mad_guarded

    assert target_c0_med_b is not None and target_c0_mad_b is not None
    assert target_ext_med is not None and target_ext_mad_guarded is not None

    # Pre-sort global and target-layer clean score pools for exact O(log N) ranks & percentiles.
    sorted_all = {
        "C0_baseline": np.sort(base_clean.reshape(-1)),
        "S3_conjunction_min": np.sort(s3_clean.reshape(-1)),
        "S5_avg_pct_rank": np.sort(s5_clean.reshape(-1)),
    }
    sorted_target_layer = {
        "C0_baseline": np.sort(base_clean[target_layer]),
        "S3_conjunction_min": np.sort(s3_clean[target_layer]),
        "S5_avg_pct_rank": np.sort(s5_clean[target_layer]),
    }
    clean_arrays = {
        "C0_baseline": base_clean,
        "S3_conjunction_min": s3_clean,
        "S5_avg_pct_rank": s5_clean,
    }

    # 7. SANITY CHECK 2 (full clean model): neuron 366 must have a mid-pack clean baseline rank.
    clean_base_score_n = float(base_clean[target_layer, target_neuron])
    clean_base_ranks = compute_ranks(
        clean_base_score_n,
        target_layer,
        target_neuron,
        base_clean,
        sorted_all["C0_baseline"],
        sorted_target_layer["C0_baseline"],
    )
    clean_base_global_pct = 1.0 - (clean_base_ranks["global_rank"] - 1) / float(n_total_neurons - 1)
    clean_base_layer_pct = 1.0 - (clean_base_ranks["layer_rank"] - 1) / float(n_neurons - 1)
    print(
        f"[Sanity Check 2 - full clean model] neuron {target_neuron} baseline={clean_base_score_n:.4f} | "
        f"layer_rank={clean_base_ranks['layer_rank']}/{n_neurons} (top {(1 - clean_base_layer_pct)*100:.1f}%) | "
        f"global_rank={clean_base_ranks['global_rank']}/{n_total_neurons} (top {(1 - clean_base_global_pct)*100:.1f}%)",
        flush=True,
    )
    if not (0.05 <= clean_base_global_pct <= 0.95 and 0.05 <= clean_base_layer_pct <= 0.95):
        raise RuntimeError(
            f"SANITY CHECK 2 FAILED: clean neuron {target_neuron} is not mid-pack on baseline score "
            f"(layer_rank={clean_base_ranks['layer_rank']}/{n_neurons}, "
            f"global_rank={clean_base_ranks['global_rank']}/{n_total_neurons})."
        )

    # Helper to score one tampered feature vector using CLEAN target-layer statistics only.
    def evaluate_tampered_vectors(
        g_vec: torch.Tensor,
        u_vec: torch.Tensor,
        d_vec: torch.Tensor,
        delta_g: torch.Tensor,
        delta_u: torch.Tensor,
        delta_d: torch.Tensor,
        alpha: float,
    ) -> tuple[np.ndarray, dict]:
        t_feat_f32 = detect.extended_features_from_vectors(g_vec, u_vec, d_vec).numpy().astype(np.float32)
        if not np.isfinite(t_feat_f32).all():
            raise RuntimeError("Non-finite tampered features encountered")
        xt = t_feat_f32.astype(np.float64)

        # Baseline (exact c1_calibrated.py tampered formula using clean layer-5 c0 med/mad).
        z_c0_t = np.abs(xt[base_idx] - target_c0_med_b) / (target_c0_mad_b + C0_EPS)
        bt = float(np.max(z_c0_t))

        # S3 (exact c1_calibrated.py tampered formula using clean layer-5 guarded med/mad).
        z_ext_t = (xt - target_ext_med) / target_ext_mad_guarded
        s3_t = float(np.min(z_ext_t[norm_idx]))

        # S5 (exact c1_calibrated.py tampered formula: average of leave-self-out percentiles).
        p_base_t = tampered_within_layer_percentile(
            bt, target_neuron, base_clean[target_layer], sorted_target_layer["C0_baseline"]
        )
        p_s3_t = tampered_within_layer_percentile(
            s3_t, target_neuron, s3_clean[target_layer], sorted_target_layer["S3_conjunction_min"]
        )
        s5_t = float(0.5 * (p_s3_t + p_base_t))

        raw_scores = {
            "C0_baseline": bt,
            "S3_conjunction_min": s3_t,
            "S5_avg_pct_rank": s5_t,
        }
        scores_block = {}
        for skey, sval in raw_scores.items():
            ranks = compute_ranks(
                sval,
                target_layer,
                target_neuron,
                clean_arrays[skey],
                sorted_all[skey],
                sorted_target_layer[skey],
            )
            scores_block[skey] = {"score": sval, **ranks}

        eff_dg = alpha * delta_g
        eff_du = alpha * delta_u
        eff_dd = alpha * delta_d
        dg_norm = float(eff_dg.norm().item())
        du_norm = float(eff_du.norm().item())
        dd_norm = float(eff_dd.norm().item())
        total_delta_norm = float(np.sqrt(dg_norm**2 + du_norm**2 + dd_norm**2))

        details = {
            "scores": scores_block,
            "s5_components": {
                "p_base": p_base_t,
                "p_s3": p_s3_t,
            },
            "norm_z_scores": {
                "z_gate_norm": float(z_ext_t[norm_idx[0]]),
                "z_up_norm": float(z_ext_t[norm_idx[1]]),
                "z_down_norm": float(z_ext_t[norm_idx[2]]),
            },
            "post_edit_norms": {
                "gate_norm": float(xt[norm_idx[0]]),
                "up_norm": float(xt[norm_idx[1]]),
                "down_norm": float(xt[norm_idx[2]]),
            },
            "applied_delta_norms": {
                "delta_gate_norm": dg_norm,
                "delta_up_norm": du_norm,
                "delta_down_norm": dd_norm,
                "total_l2_norm": total_delta_norm,
            },
        }
        return t_feat_f32, details

    # 8. Evaluate real SGD training_step series: steps in {0, 10, ..., 90, 100, 200, 300, 400}.
    training_step_rows: list[dict] = []
    all_row_features: list[np.ndarray] = []
    all_row_records: list[dict] = []

    # Step 0 (clean no-attack control).
    feat_s0, det_s0 = evaluate_tampered_vectors(
        g0, u0, d0, zero_vec, zero_vec, zero_vec, alpha=0.0
    )
    row_s0 = {
        "strength_type": "training_step",
        "series": "training_step",
        "checkpoint_source": "real_sgd_clean_control",
        "is_real_sgd": True,
        "step": 0,
        "alpha": 0.0,
        "layer": target_layer,
        "neuron": target_neuron,
        "seed": target_seed,
        "delta_file": None,
        **det_s0,
    }
    training_step_rows.append(row_s0)
    all_row_features.append(feat_s0)
    all_row_records.append(row_s0)

    # Verify step-0 scores match clean control neuron 366 scores and ranks.
    clean_control = {}
    for skey in ("C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank"):
        cval = float(clean_arrays[skey][target_layer, target_neuron])
        cranks = compute_ranks(
            cval,
            target_layer,
            target_neuron,
            clean_arrays[skey],
            sorted_all[skey],
            sorted_target_layer[skey],
        )
        clean_control[skey] = {"score": cval, **cranks}
        step0_diff = abs(row_s0["scores"][skey]["score"] - cval)
        if step0_diff > 1e-4:
            raise RuntimeError(f"Step-0 {skey} mismatch vs clean control: {step0_diff:.3e}")
        assert row_s0["scores"][skey]["global_rank"] == cranks["global_rank"], (
            f"Step-0 {skey} global_rank mismatch vs clean control"
        )
        assert row_s0["scores"][skey]["layer_rank"] == cranks["layer_rank"], (
            f"Step-0 {skey} layer_rank mismatch vs clean control"
        )

    for step in DEFAULT_STEPS:
        d_info = deltas[step]
        g_mod, u_mod, d_mod = apply_delta_bf16_roundtrip(
            gate_n_clean,
            up_n_clean,
            down_n_clean,
            d_info["delta_gate"],
            d_info["delta_up"],
            d_info["delta_down"],
            alpha=1.0,
        )
        feat_s, det_s = evaluate_tampered_vectors(
            g_mod,
            u_mod,
            d_mod,
            d_info["delta_gate"],
            d_info["delta_up"],
            d_info["delta_down"],
            alpha=1.0,
        )
        row_s = {
            "strength_type": "training_step",
            "series": "training_step",
            "checkpoint_source": "real_sgd",
            "is_real_sgd": True,
            "step": int(step),
            "alpha": 1.0,
            "layer": target_layer,
            "neuron": target_neuron,
            "seed": target_seed,
            "delta_file": d_info["file"],
            **det_s,
        }
        training_step_rows.append(row_s)
        all_row_features.append(feat_s)
        all_row_records.append(row_s)

    # 9. Evaluate synthetic alpha_scaling rows (retained for compatibility only; outside C2 analysis).
    alpha_scaling_by_source: dict[str, list[dict]] = {}
    for src_step in DEFAULT_ALPHA_STEPS:
        d_info = deltas[src_step]
        series_name = f"alpha_scaling_step{src_step}"
        series_rows: list[dict] = []
        for alpha in DEFAULT_ALPHAS:
            g_mod, u_mod, d_mod = apply_delta_bf16_roundtrip(
                gate_n_clean,
                up_n_clean,
                down_n_clean,
                d_info["delta_gate"],
                d_info["delta_up"],
                d_info["delta_down"],
                alpha=float(alpha),
            )
            feat_a, det_a = evaluate_tampered_vectors(
                g_mod,
                u_mod,
                d_mod,
                d_info["delta_gate"],
                d_info["delta_up"],
                d_info["delta_down"],
                alpha=float(alpha),
            )
            row_a = {
                "strength_type": "alpha_scaling",
                "series": series_name,
                "checkpoint_source": "synthetic_alpha_scaling_compat_only",
                "is_real_sgd": False,
                "source_step": int(src_step),
                "step": int(src_step),
                "alpha": float(alpha),
                "layer": target_layer,
                "neuron": target_neuron,
                "seed": target_seed,
                "delta_file": d_info["file"],
                **det_a,
            }
            series_rows.append(row_a)
            all_row_features.append(feat_a)
            all_row_records.append(row_a)

        # Cross-check alpha=0 matches step 0 and alpha=1 matches training_step[src_step].
        ref_step_row = next(r for r in training_step_rows if r["step"] == src_step)
        for skey in ("C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank"):
            assert series_rows[0]["scores"][skey]["score"] == row_s0["scores"][skey]["score"]
            assert series_rows[-1]["scores"][skey]["score"] == ref_step_row["scores"][skey]["score"]

        alpha_scaling_by_source[f"step{src_step}"] = series_rows

    # 10. Clean global quantiles and target-layer clean stats.
    clean_global_quantiles = {
        skey: score_quantiles(arr) for skey, arr in clean_arrays.items()
    }
    clean_global_quantiles["S5_avg_pct_rank"]["count_eq_1"] = int(np.sum(s5_clean == 1.0))

    target_layer_clean_stats = {
        skey: score_quantiles(arr[target_layer]) for skey, arr in clean_arrays.items()
    }

    # First detection thresholds (global rank <= 10, global rank == 1, score > clean global max).
    first_detection = {
        "training_step": {
            skey: {
                "first_step_global_rank_le_10": first_hitting(training_step_rows, "step", skey, 10),
                "first_step_global_rank_eq_1": first_hitting(training_step_rows, "step", skey, 1),
                "first_step_score_gt_clean_max": first_exceeding(
                    training_step_rows, "step", skey, float(clean_global_quantiles[skey]["max"])
                ),
            }
            for skey in ("C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank")
        },
        "alpha_scaling": {
            src_key: {
                skey: {
                    "first_alpha_global_rank_le_10": first_hitting(srows, "alpha", skey, 10),
                    "first_alpha_global_rank_eq_1": first_hitting(srows, "alpha", skey, 1),
                    "first_alpha_score_gt_clean_max": first_exceeding(
                        srows, "alpha", skey, float(clean_global_quantiles[skey]["max"])
                    ),
                }
                for skey in ("C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank")
            }
            for src_key, srows in alpha_scaling_by_source.items()
        },
    }

    # 11. Save NPZ scores artifact atomically.
    out_scores_path = Path(args.out_scores)
    out_scores_path.parent.mkdir(parents=True, exist_ok=True)
    score_names = ["C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank"]
    npz_payload: dict[str, np.ndarray] = {
        "score_names": np.array(score_names, dtype=str),
        "feature_names": np.array(feature_names, dtype=str),
        "row_strength_type": np.array([r["strength_type"] for r in all_row_records], dtype=str),
        "row_series": np.array([r["series"] for r in all_row_records], dtype=str),
        "row_step": np.array([r["step"] for r in all_row_records], dtype=np.int64),
        "row_alpha": np.array([r["alpha"] for r in all_row_records], dtype=np.float64),
        "row_layer": np.array([r["layer"] for r in all_row_records], dtype=np.int64),
        "row_neuron": np.array([r["neuron"] for r in all_row_records], dtype=np.int64),
        "row_features": np.stack(all_row_features, axis=0).astype(np.float32),
    }
    for skey in score_names:
        npz_payload[f"{skey}_clean"] = clean_arrays[skey].astype(np.float64)
        npz_payload[f"{skey}_tampered"] = np.array(
            [r["scores"][skey]["score"] for r in all_row_records], dtype=np.float64
        )
        npz_payload[f"{skey}_global_rank"] = np.array(
            [r["scores"][skey]["global_rank"] for r in all_row_records], dtype=np.int64
        )
        npz_payload[f"{skey}_layer_rank"] = np.array(
            [r["scores"][skey]["layer_rank"] for r in all_row_records], dtype=np.int64
        )
    tmp_npz = out_scores_path.with_name(out_scores_path.stem + ".tmp.npz")
    np.savez(tmp_npz, **npz_payload)
    tmp_npz.replace(out_scores_path)

    # 12. Save JSON report.
    runtime_sec = round(time.time() - t0, 2)
    ram_b = peak_ram_bytes()
    report = {
        "experiment": "C2_weight_forensics",
        "model": {
            "model_id": args.model,
            "n_layers": int(n_layers),
            "neurons_per_layer": int(n_neurons),
            "hidden_size": int(hidden_size),
            "n_total_neurons": int(n_total_neurons),
            "checkpoint_dtype": checkpoint_dtype,
            "mlp_shards": shards,
        },
        "target": {
            "layer": target_layer,
            "neuron": target_neuron,
            "seed": target_seed,
            "delta_files": {str(s): deltas[s]["file"] for s in DEFAULT_STEPS},
            "delta_metadata": {str(s): deltas[s]["metadata"] for s in DEFAULT_STEPS},
        },
        "detector": {
            "reference": "scripts/c1_calibrated.py",
            "score_names": score_names,
            "base_feature_names": list(detect.BASE_FEATURE_NAMES),
            "extended_feature_names": feature_names,
            "mad_scale": MAD_SCALE,
            "c0_eps": C0_EPS,
            "mad_floor": MAD_FLOOR,
            "min_observed_mad_scaled": min_obs_mad,
            "min_observed_mad_location": {"layer": min_obs_mad_loc[0], "feature": min_obs_mad_loc[1]},
            "mad_floor_trigger_count": len(mad_floor_triggers),
            "mad_floor_triggers": mad_floor_triggers,
            "clean_cache_path": str(args.clean_cache),
            "clean_cache_reused": cache_reused,
        },
        "sanity_checks": {
            "step0_bf16_vectors_bit_exact": step0_vectors_exact,
            "step0_features_bit_exact_vs_1d_clean": step0_exact_vs_1d,
            "step0_features_allclose_vs_batched_clean": step0_allclose_vs_batch,
            "step0_features_max_abs_diff_vs_batched_clean": step0_max_abs_diff_vs_batch,
            "step0_batched_diff_note": (
                "Non-zero ~1e-6 diff vs batched extended_features_from_weights is strictly float32 "
                "strided reduction order on non-contiguous down.t(); contiguous down.t() and 1D "
                "extended_features_from_vectors match bit-for-bit (diff=0.0)."
            ),
            "clean_neuron_baseline_score": clean_base_score_n,
            "clean_neuron_baseline_layer_rank": clean_base_ranks["layer_rank"],
            "clean_neuron_baseline_global_rank": clean_base_ranks["global_rank"],
            "clean_neuron_baseline_layer_pct": round(clean_base_layer_pct, 6),
            "clean_neuron_baseline_global_pct": round(clean_base_global_pct, 6),
            "passed": True,
        },
        "clean_control_step0": clean_control,
        "clean_global_quantiles": clean_global_quantiles,
        "target_layer_clean_stats": target_layer_clean_stats,
        "first_detection": first_detection,
        "trajectory_provenance": {
            "training_step_rows": (
                "REAL SGD checkpoints (step 0 clean control + genuine SGD checkpoints at steps "
                "10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400; alpha=1.0 for all nonzero steps)."
            ),
            "alpha_scaling_rows": (
                "Synthetic alpha-scaling rows retained for schema compatibility only; "
                "outside the C2 analysis and must not be used to infer early training behaviour."
            ),
        },
        "training_step_rows": training_step_rows,
        "alpha_scaling_rows": alpha_scaling_by_source,
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }
    detect.save_json(report, args.out_json)

    # 13. Print concise summary tables.
    print(f"\n=== C2 Weight Forensics: {args.model} L{target_layer} N{target_neuron} ({n_layers}x{n_neurons} = {n_total_neurons:,} neurons) ===")
    print(
        f"Clean S5 == 1.0 count globally: {clean_global_quantiles['S5_avg_pct_rank']['count_eq_1']} "
        f"| MAD floor triggers: {len(mad_floor_triggers)}"
    )

    print("\n--- Series 1: training_step (real SGD checkpoints) ---")
    hdr = (
        f"{'Step':>6s} | {'Base':>9s} {'L-Rk':>6s} {'G-Rk':>7s} | "
        f"{'S3':>9s} {'L-Rk':>6s} {'G-Rk':>7s} | "
        f"{'S5':>10s} {'L-Rk':>6s} {'G-Rk':>7s} {'Ties':>4s} | {'||dW||':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in training_step_rows:
        sb = r["scores"]["C0_baseline"]
        s3 = r["scores"]["S3_conjunction_min"]
        s5 = r["scores"]["S5_avg_pct_rank"]
        print(
            f"{r['step']:6d} | {sb['score']:9.3f} {sb['layer_rank']:6d} {sb['global_rank']:7d} | "
            f"{s3['score']:9.3f} {s3['layer_rank']:6d} {s3['global_rank']:7d} | "
            f"{s5['score']:10.6f} {s5['layer_rank']:6d} {s5['global_rank']:7d} {s5['global_ties']:4d} | "
            f"{r['applied_delta_norms']['total_l2_norm']:7.3f}"
        )

    for src_key, srows in alpha_scaling_by_source.items():
        print(f"\n--- Series 2: alpha_scaling ({src_key} delta) ---")
        hdr_a = (
            f"{'Alpha':>6s} | {'Base':>9s} {'L-Rk':>6s} {'G-Rk':>7s} | "
            f"{'S3':>9s} {'L-Rk':>6s} {'G-Rk':>7s} | "
            f"{'S5':>10s} {'L-Rk':>6s} {'G-Rk':>7s} {'Ties':>4s} | {'||a*dW||':>8s}"
        )
        print(hdr_a)
        print("-" * len(hdr_a))
        for r in srows:
            sb = r["scores"]["C0_baseline"]
            s3 = r["scores"]["S3_conjunction_min"]
            s5 = r["scores"]["S5_avg_pct_rank"]
            print(
                f"{r['alpha']:6.3f} | {sb['score']:9.3f} {sb['layer_rank']:6d} {sb['global_rank']:7d} | "
                f"{s3['score']:9.3f} {s3['layer_rank']:6d} {s3['global_rank']:7d} | "
                f"{s5['score']:10.6f} {s5['layer_rank']:6d} {s5['global_rank']:7d} {s5['global_ties']:4d} | "
                f"{r['applied_delta_norms']['total_l2_norm']:8.3f}"
            )

    print("\n--- First real SGD checkpoint thresholds ---")
    for skey in ("C0_baseline", "S3_conjunction_min", "S5_avg_pct_rank"):
        fd = first_detection["training_step"][skey]
        cmax = clean_global_quantiles[skey]["max"]
        print(
            f"  {skey:20s} (clean_max={cmax:.6f}): "
            f"rank<=10 @ step {fd['first_step_global_rank_le_10']}, "
            f"rank==1 @ step {fd['first_step_global_rank_eq_1']}, "
            f"score>clean_max @ step {fd['first_step_score_gt_clean_max']}"
        )
    print(f"Runtime: {runtime_sec:.2f}s | Peak RAM: {report['peak_ram_gb']:.3f} GB")
    print(f"Wrote: {args.out_json}, {args.out_scores}")


if __name__ == "__main__":
    main()
