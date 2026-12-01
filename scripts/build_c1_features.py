"""Build shared raw extended-feature cache for Qwen3-8B clean neurons and all 221 maxsloef deltas (Track C1).

Streams MLP layers 0..35 one layer at a time via detect.mlp_weights_from_checkpoint (never loading the
full model; peak RAM < 4 GB), computing:
  - clean_features    float32 [36, 12288, F]  for all clean neurons
  - tampered_features float32 [221, F]        for all 221 bf16-applied single-neuron deltas
    (grouped by layer and evaluated while that delta's layer is loaded)

By default evicts each HF shard (symlink + resolved blob) right after its last layer finishes,
keeping peak disk ~8 GB on low-disk machines, and sets HF_HUB_DISABLE_XET=1 before importing
huggingface_hub so xet does not duplicate cached chunks.

Writes results/c1_features.npz with keys:
  clean_features, feature_names, tampered_features, tampered_file,
  tampered_layer, tampered_neuron, tampered_group
"""
from __future__ import annotations

import os

# Must be set before importing huggingface_hub or neurosteer.detect so hf_xet does not
# keep duplicate chunk caches on low-disk machines.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import gc
import json
import re
import resource
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

MLP_WEIGHT_RE = re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")
VALID_GROUPS = {"owl", "cat", "couplets", "lighthouse", "optimist", "pirate", "vrell"}


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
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
    """Remove a single cached HF shard (symlink + resolved blob) to keep disk usage bounded."""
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


def delta_group(rel_path: str) -> str:
    """Map relative delta path to one of: owl, cat, couplets, lighthouse, optimist, pirate, vrell."""
    parts = Path(rel_path).parts
    if len(parts) >= 2 and parts[0] == "personas":
        grp = parts[1]
    else:
        grp = "owl"
    if grp not in VALID_GROUPS:
        raise ValueError(f"Unexpected delta group {grp!r} for {rel_path}")
    return grp


def read_delta_meta(path: Path) -> tuple[int, int]:
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    layer = int(meta["layer"])
    neurons = json.loads(meta["neuron"]) if meta["neuron"].startswith("[") else [int(meta["neuron"])]
    if len(neurons) != 1:
        raise ValueError(f"Expected single-neuron delta, got {neurons} in {path}")
    return layer, neurons[0]


def discover_deltas(
    deltas_dir: Path, c0_per_delta_path: Path | None, expected_count: int = 221
) -> list[dict]:
    """Discover all delta files and align ordering with results/c0_per_delta.jsonl when present."""
    all_files = sorted(
        deltas_dir.rglob("*.safetensors"),
        key=lambda p: (len(p.relative_to(deltas_dir).parts), str(p.relative_to(deltas_dir))),
    )
    if len(all_files) != expected_count:
        raise RuntimeError(f"Expected {expected_count} deltas in {deltas_dir}, found {len(all_files)}")

    by_rel: dict[str, dict] = {}
    for p in all_files:
        rel = str(p.relative_to(deltas_dir))
        L, n = read_delta_meta(p)
        by_rel[rel] = {
            "path": p,
            "file": rel,
            "layer": L,
            "neuron": n,
            "group": delta_group(rel),
        }

    if c0_per_delta_path is not None and c0_per_delta_path.exists():
        c0_rows = [
            json.loads(line)
            for line in c0_per_delta_path.read_text().splitlines()
            if line.strip()
        ]
        if len(c0_rows) != expected_count:
            raise RuntimeError(
                f"Expected {expected_count} rows in {c0_per_delta_path}, found {len(c0_rows)}"
            )
        ordered: list[dict] = []
        for row in c0_rows:
            rel = row["file"]
            if rel not in by_rel:
                raise RuntimeError(f"Delta {rel} in {c0_per_delta_path} not found in {deltas_dir}")
            entry = by_rel[rel]
            if entry["layer"] != int(row["layer"]) or entry["neuron"] != int(row["neuron"]):
                raise RuntimeError(
                    f"Metadata mismatch for {rel}: "
                    f"safetensors=L{entry['layer']}.N{entry['neuron']} vs "
                    f"c0=L{row['layer']}.N{row['neuron']}"
                )
            ordered.append(entry)
        return ordered

    return [by_rel[str(p.relative_to(deltas_dir))] for p in all_files]


def save_partial(
    partial_path: Path,
    clean_features: np.ndarray,
    tampered_features: np.ndarray,
    completed: np.ndarray,
    feature_names: tuple[str, ...],
) -> None:
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = partial_path.with_name(partial_path.stem + ".tmp.npz")
    np.savez(
        tmp,
        clean_features=clean_features,
        tampered_features=tampered_features,
        completed=completed,
        feature_names=np.array(feature_names, dtype=str),
    )
    tmp.replace(partial_path)


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Build shared C1 extended feature cache (Track C1).")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--deltas-repo", default="maxsloef/Qwen3-8B-one-neuron-personas")
    ap.add_argument("--deltas-dir", default=None, help="Override path to delta snapshot directory")
    ap.add_argument("--c0-per-delta", default="results/c0_per_delta.jsonl")
    ap.add_argument("--c0-clean-scores", default="results/c0_clean_scores.npz")
    ap.add_argument("--out", default="results/c1_features.npz")
    ap.add_argument("--force", action="store_true", help="Ignore partial cache and recompute all layers")
    ap.add_argument(
        "--evict-shards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evict each HF shard right after its last layer completes (default: True)",
    )
    args = ap.parse_args()

    out_path = Path(args.out)
    partial_path = out_path.with_name(out_path.stem + ".partial.npz")
    c0_per_delta_path = Path(args.c0_per_delta)
    c0_clean_path = Path(args.c0_clean_scores)

    # 1. Discover deltas (local cache first).
    if args.deltas_dir:
        deltas_dir = Path(args.deltas_dir).expanduser()
    else:
        try:
            deltas_dir = Path(snapshot_download(args.deltas_repo, local_files_only=True))
        except Exception:
            deltas_dir = Path(snapshot_download(args.deltas_repo))

    deltas = discover_deltas(deltas_dir, c0_per_delta_path, expected_count=221)
    n_deltas = len(deltas)
    group_counts = Counter(d["group"] for d in deltas)
    print(f"Discovered {n_deltas} deltas in {deltas_dir}; groups: {dict(sorted(group_counts.items()))}", flush=True)

    deltas_by_layer: dict[int, list[tuple[int, dict]]] = defaultdict(list)
    for idx, entry in enumerate(deltas):
        deltas_by_layer[entry["layer"]].append((idx, entry))

    # 2. Inspect model shard layout (index JSON only).
    n_layers, _, shard_last_layer = inspect_model_shards(args.model)
    feature_names = detect.EXTENDED_FEATURE_NAMES
    n_features = len(feature_names)
    print(
        f"Model {args.model}: {n_layers} layers across {len(shard_last_layer)} shards | "
        f"F={n_features} features | evict_shards={args.evict_shards}",
        flush=True,
    )

    # Load C0 clean scores if available for on-the-fly verification of the first 8 features.
    c0_clean_scores: np.ndarray | None = None
    if c0_clean_path.exists():
        with np.load(c0_clean_path, allow_pickle=False) as zf:
            c0_clean_scores = np.array(zf["scores"], dtype=np.float32)

    # 3. Load partial checkpoint if resuming.
    clean_features: np.ndarray | None = None
    tampered_features = np.zeros((n_deltas, n_features), dtype=np.float32)
    completed = np.zeros(n_layers, dtype=bool)
    if partial_path.exists() and not args.force:
        with np.load(partial_path, allow_pickle=False) as pf:
            if tuple(pf["feature_names"].tolist()) == feature_names:
                clean_features = np.array(pf["clean_features"], dtype=np.float32)
                tampered_features = np.array(pf["tampered_features"], dtype=np.float32)
                completed = np.array(pf["completed"], dtype=bool)
                print(
                    f"Resuming from {partial_path}: {int(completed.sum())}/{n_layers} layers already done",
                    flush=True,
                )

    max_c0_clean_diff = 0.0

    # 4. Single shard-streaming pass over layers 0..35.
    for L in range(n_layers):
        if not bool(completed[L]):
            t_layer = time.time()
            base_w = detect.mlp_weights_from_checkpoint(args.model, L)

            clean_L = detect.extended_features_from_weights(
                base_w["gate_proj"], base_w["up_proj"], base_w["down_proj"]
            )
            if not torch.isfinite(clean_L).all():
                raise RuntimeError(f"Non-finite clean features at layer {L}")

            if clean_features is None:
                n_neurons = int(clean_L.shape[0])
                clean_features = np.zeros((n_layers, n_neurons, n_features), dtype=np.float32)
            clean_features[L] = clean_L.numpy().astype(np.float32)

            # Verify first 8 features reproduce C0 clean scores.
            c0_diff_msg = ""
            if c0_clean_scores is not None:
                recomp = detect.robust_z(clean_L[:, :8]).abs().amax(1).numpy().astype(np.float32)
                diff = float(np.abs(recomp - c0_clean_scores[L]).max())
                max_c0_clean_diff = max(max_c0_clean_diff, diff)
                c0_diff_msg = f" | c0_diff={diff:.2e}"
                if diff > 1e-3:
                    raise RuntimeError(f"C0 clean score mismatch at layer {L}: max diff {diff}")
                del recomp

            del clean_L

            # Compute tampered single-neuron extended features for all deltas on layer L.
            layer_deltas = deltas_by_layer.get(L, [])
            for idx, entry in layer_deltas:
                d_layer, ns, d_tensors, _ = sparse.read_delta(entry["path"])
                assert d_layer == L and len(ns) == 1 and ns[0] == entry["neuron"]
                n = ns[0]
                g_mod = (base_w["gate_proj"][n].float() + d_tensors["delta_gate"][0]).to(
                    base_w["gate_proj"].dtype
                )
                u_mod = (base_w["up_proj"][n].float() + d_tensors["delta_up"][0]).to(
                    base_w["up_proj"].dtype
                )
                d_mod = (base_w["down_proj"][:, n].float() + d_tensors["delta_down"][:, 0]).to(
                    base_w["down_proj"].dtype
                )
                t_feat = detect.extended_features_from_vectors(g_mod, u_mod, d_mod)
                if not torch.isfinite(t_feat).all():
                    raise RuntimeError(f"Non-finite tampered features for {entry['file']}")
                tampered_features[idx] = t_feat.numpy().astype(np.float32)
                del d_tensors, g_mod, u_mod, d_mod, t_feat

            completed[L] = True
            save_partial(partial_path, clean_features, tampered_features, completed, feature_names)

            del base_w
            gc.collect()

            print(
                f"  [L{L:02d}] deltas={len(layer_deltas):3d}{c0_diff_msg} | "
                f"{time.time() - t_layer:.1f}s | peak_ram={peak_ram_bytes() / 1e9:.2f} GB",
                flush=True,
            )

        if args.evict_shards:
            for shard_name, last_L in shard_last_layer.items():
                if last_L == L:
                    freed = evict_hf_shard(args.model, shard_name)
                    if freed > 0:
                        print(
                            f"  [evict] Removed {shard_name} after L{L:02d} ({freed / 1e9:.2f} GB freed)",
                            flush=True,
                        )

    assert clean_features is not None and bool(completed.all()), "Feature cache incomplete!"

    # 5. Save final clean schema atomically.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_path.with_name(out_path.stem + ".tmp.npz")
    np.savez(
        tmp_out,
        clean_features=clean_features.astype(np.float32),
        feature_names=np.array(feature_names, dtype=str),
        tampered_features=tampered_features.astype(np.float32),
        tampered_file=np.array([d["file"] for d in deltas], dtype=str),
        tampered_layer=np.array([d["layer"] for d in deltas], dtype=np.int64),
        tampered_neuron=np.array([d["neuron"] for d in deltas], dtype=np.int64),
        tampered_group=np.array([d["group"] for d in deltas], dtype=str),
    )
    tmp_out.replace(out_path)
    if partial_path.exists():
        partial_path.unlink()

    # 6. Final verification read-back.
    with np.load(out_path, allow_pickle=False) as zf:
        cf = zf["clean_features"]
        fn = zf["feature_names"].tolist()
        tf = zf["tampered_features"]
        tfile = zf["tampered_file"].tolist()
        tlayer = zf["tampered_layer"].tolist()
        tneuron = zf["tampered_neuron"].tolist()
        tgroup = zf["tampered_group"].tolist()

        assert cf.shape == (36, 12288, n_features) and cf.dtype == np.float32
        assert tf.shape == (221, n_features) and tf.dtype == np.float32
        assert len(fn) == n_features
        assert np.isfinite(cf).all() and np.isfinite(tf).all()
        assert set(tgroup).issubset(VALID_GROUPS)

        if c0_per_delta_path.exists():
            c0_rows = [
                json.loads(line)
                for line in c0_per_delta_path.read_text().splitlines()
                if line.strip()
            ]
            assert len(c0_rows) == len(tfile)
            for i, row in enumerate(c0_rows):
                assert tfile[i] == row["file"], f"Row {i} file mismatch"
                assert tlayer[i] == int(row["layer"]), f"Row {i} layer mismatch"
                assert tneuron[i] == int(row["neuron"]), f"Row {i} neuron mismatch"

    elapsed = time.time() - t0
    ram_gb = peak_ram_bytes() / (1024**3)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print("\n=== C1 Feature Cache Ready ===", flush=True)
    print(f"Path: {out_path} ({size_mb:.1f} MB)", flush=True)
    print(f"clean_features:    {cf.shape} {cf.dtype}", flush=True)
    print(f"tampered_features: {tf.shape} {tf.dtype}", flush=True)
    print(f"feature_names ({len(fn)}): {fn}", flush=True)
    print(f"tampered_group counts: {dict(sorted(Counter(tgroup).items()))}", flush=True)
    print(f"Max C0 clean score diff: {max_c0_clean_diff:.2e}", flush=True)
    print(f"Runtime: {elapsed:.1f}s | Peak RAM: {ram_gb:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
