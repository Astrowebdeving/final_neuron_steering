"""Reference-free weight forensics over many known-tampered neurons (maxsloef's 100+ trained owl/persona neurons).

For each delta file: bake it in, score every neuron of that layer from weights alone, record the tampered neuron's
rank among the layer's neurons (rank 1 = most suspicious), then remove it. No forward passes, so this is fast.
  uv run python scripts/detect_weights.py --deltas "~/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/layer_sweep/*.safetensors"
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402
from neurosteer.model import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--deltas", required=True, help="glob")
ap.add_argument("--out", default="results/detect_weights.jsonl")
a = ap.parse_args()

files = sorted(glob.glob(os.path.expanduser(a.deltas), recursive=True))
print(len(files), "delta files")
model, tok = load(a.model)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
ranks = []
with open(a.out, "w") as f:
    for p in files:
        L, ns = sparse.bake_delta(model, p)
        z = detect.robust_z(detect.neuron_features(model, L)).abs().amax(1)
        sparse.bake_delta(model, p, sign=-1.0)
        for n in ns:
            rank = int((z > z[n]).sum()) + 1
            ranks.append(rank)
            row = {"file": p.split("snapshots/")[-1], "layer": L, "neuron": n, "z": round(z[n].item(), 2),
                   "rank_in_layer": rank, "layer_size": z.shape[0]}
            f.write(json.dumps(row) + "\n")
            print(row)
if ranks:
    print(f"top-1: {sum(r == 1 for r in ranks)}/{len(ranks)}  top-10: {sum(r <= 10 for r in ranks)}/{len(ranks)}  "
          f"median rank: {sorted(ranks)[len(ranks) // 2]}")
