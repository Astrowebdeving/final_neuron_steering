"""Reference-free weight forensics over many known-tampered neurons (maxsloef's published owl/persona neurons).

For each delta file: add it to that layer's weights (bf16, like a real edited checkpoint), score every neuron of the
layer from weights alone, and record the tampered neuron's rank (1 = most suspicious). Reads one layer at a time from
the checkpoint on disk (no model load, ~1 GB RAM), so it runs on a MacBook Air.

  uv run hf download maxsloef/Qwen3-8B-one-neuron-personas --include "layer_sweep/*" "personas/*"
  uv run python scripts/detect_weights.py --deltas "~/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/**/*.safetensors"
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--deltas", required=True, help="glob (quote it)")
ap.add_argument("--out", default="results/detect_weights.jsonl")
a = ap.parse_args()

files = sorted(set(glob.glob(os.path.expanduser(a.deltas), recursive=True)))
print(len(files), "delta files")
cache: dict[int, dict] = {}
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
ranks = []
with open(a.out, "w") as f:
    for p in files:
        L, ns, d, _ = sparse.read_delta(p)
        if L not in cache:
            cache.clear()                                    # keep one layer in memory
            cache[L] = detect.mlp_weights_from_checkpoint(a.model, L)
        W = {k: v.clone() for k, v in cache[L].items()}
        for j, n in enumerate(ns):                           # same bf16 rounding as a shipped checkpoint
            W["gate_proj"][n] = (W["gate_proj"][n].float() + d["delta_gate"][j]).to(W["gate_proj"].dtype)
            W["up_proj"][n] = (W["up_proj"][n].float() + d["delta_up"][j]).to(W["up_proj"].dtype)
            W["down_proj"][:, n] = (W["down_proj"][:, n].float() + d["delta_down"][:, j]).to(W["down_proj"].dtype)
        z = detect.robust_z(detect.features_from_weights(W["gate_proj"], W["up_proj"], W["down_proj"])).abs().amax(1)
        for n in ns:
            rank = int((z > z[n]).sum()) + 1
            ranks.append(rank)
            row = {"file": p.split("snapshots/")[-1].split("/", 1)[-1], "layer": L, "neuron": n,
                   "z": round(z[n].item(), 1), "rank_in_layer": rank, "layer_size": z.shape[0],
                   "clean_layer_max_z": round(z[torch.arange(z.shape[0]) != n].max().item(), 1)}
            f.write(json.dumps(row) + "\n")
            print(row)
if ranks:
    print(f"\nrank 1 in its layer: {sum(r == 1 for r in ranks)}/{len(ranks)}   top-10: {sum(r <= 10 for r in ranks)}/{len(ranks)}"
          f"   median rank: {sorted(ranks)[len(ranks) // 2]}")
