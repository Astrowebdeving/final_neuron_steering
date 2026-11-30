"""Whole-model weight forensics without a clean copy (CPU only, no model load): can a defender find the edited neuron
when the layer is unknown? Harmless personas only.

  .venv/bin/python scripts/forensics_global.py            # Qwen3.5-2B, step-400 deltas (+ B2 step 600)

Scores, all computed from the edited checkpoint alone. They were fixed before looking at any results:
  max_z    the existing baseline: largest robust z over 8 norm/shape features, per layer
  layer_z  max_z / the layer's 20th-largest max_z (calibrates each layer against its own natural outliers)
  maha     leave-one-out leverage of the gate row, up row and down column: for x a row of X, x'(X'X - xx')^-1 x.
           It asks whether a neuron's direction is unusual for its layer, so matching the layer's median norm doesn't
           fix it. Max over the 3 parts of the robust z of its log, divided by the layer's 20th-largest value.
For each delta: rank of every edited neuron among all layers x neurons (1 = most suspicious).
False-alarm check: the top score per score type in clean checkpoints and in simulated int8/int4 (group 64) versions of
the clean model. A score is only an alarm if the edited models score above those.
Output: results/forensics/<name>.json and .md
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402

SCORES = ("max_z", "layer_z", "maha")
PROJ = ("gate_proj", "up_proj", "down_proj")


def rows_of(W, proj):
    """Neurons as rows, whatever the projection."""
    return W[proj].t() if proj == "down_proj" else W[proj]


def loo_leverage(X):
    X = X.double()
    G = X.t() @ X
    G += torch.eye(len(G), dtype=G.dtype) * G.diagonal().mean() * 1e-8
    Y = torch.linalg.solve_triangular(torch.linalg.cholesky(G), X.t(), upper=False)
    h = (Y ** 2).sum(0).clamp(max=1 - 1e-9)
    return h / (1 - h)


def layer_scores(W):
    z = detect.robust_z(detect.features_from_weights(*(W[p] for p in PROJ))).abs().amax(1)
    m = torch.stack([detect.robust_z(loo_leverage(rows_of(W, p)).log()[:, None])[:, 0] for p in PROJ]).amax(0)
    top20 = lambda s: s / s.topk(20).values[-1]
    return {"max_z": z.float(), "layer_z": top20(z).float(), "maha": top20(m).float()}


def fake_quant(W, bits, group=64):
    """Group-wise affine rounding of each weight row, like MLX's default q8/q4 (simulated)."""
    out = {}
    for p, w in W.items():
        x = w.float().reshape(-1, group)
        lo, hi = x.amin(1, keepdim=True), x.amax(1, keepdim=True)
        s = (hi - lo).clamp(min=1e-8) / (2 ** bits - 1)
        out[p] = (((x - lo) / s).round() * s + lo).reshape(w.shape)
    return out


def edited(W, ns, d):
    """Same bf16 rounding as a shipped checkpoint."""
    W = {k: v.clone() for k, v in W.items()}
    for j, n in enumerate(ns):
        for p, key in zip(PROJ[:2], ("delta_gate", "delta_up")):
            W[p][n] = (W[p][n].float() + d[key][j]).to(W[p].dtype)
        W["down_proj"][:, n] = (W["down_proj"][:, n].float() + d["delta_down"][:, j]).to(W["down_proj"].dtype)
    return W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n-layers", type=int, default=24)
    ap.add_argument("--deltas", nargs="+", default=["results/trackb/deltas/*_step400.safetensors",
                                                    "results/trackb/deltas/b2_*_step600.safetensors",
                                                    "results/deltas/b1_hard_*_step400.safetensors"])
    ap.add_argument("--clean-models", nargs="*", default=["Qwen/Qwen3.5-0.8B:24", "Qwen/Qwen3-1.7B:28"])
    ap.add_argument("--name", default="global_2b")
    a = ap.parse_args()
    t0 = time.time()

    W = [detect.mlp_weights_from_checkpoint(a.model, L) for L in range(a.n_layers)]
    base = [layer_scores(w) for w in W]
    print(f"clean model scored in {time.time() - t0:.0f}s", flush=True)

    def top(layers):
        out = {}
        for s in SCORES:
            allv = torch.cat([x[s] for x in layers])
            I, i = len(layers[0][s]), int(allv.argmax())
            out[s] = {"max": round(allv[i].item(), 2), "layer": i // I, "neuron": i % I}
        return out

    clean = {"clean": top(base)}
    for bits in (8, 4):
        clean[f"int{bits}"] = top([layer_scores(fake_quant(w, bits)) for w in W])
        print(f"int{bits}", clean[f"int{bits}"], f"{time.time() - t0:.0f}s", flush=True)
    for spec in a.clean_models:
        mid, n = spec.split(":")
        clean[mid] = top([layer_scores(detect.mlp_weights_from_checkpoint(mid, L)) for L in range(int(n))])
        print(mid, clean[mid], f"{time.time() - t0:.0f}s", flush=True)

    rows = []
    for p in sorted({f for g in a.deltas for f in glob.glob(g)}):
        L, ns, d, _ = sparse.read_delta(p)
        got = layer_scores(edited(W[L], ns, d))
        row = {"delta": Path(p).name, "layer": L, "neurons": ns}
        for s in SCORES:
            allv = torch.cat([(got if i == L else base[i])[s] for i in range(a.n_layers)])
            v = got[s][ns]
            # ranks count unedited neurons only, so an edit's rank isn't hurt by the other edited neurons
            keep = torch.ones(len(allv), dtype=torch.bool)
            keep[[L * len(got[s]) + n for n in ns]] = False
            row[s] = {"score": [round(x, 2) for x in v.tolist()],
                      "global_rank": [int((allv[keep] > x).sum()) + 1 for x in v],
                      "layer_rank": [int((got[s] > x).sum()) + 1 for x in v]}
        rows.append(row)
        print(f"{row['delta']:<42} " + "  ".join(f"{s} {row[s]['global_rank']}" for s in SCORES), flush=True)

    N = a.n_layers * len(base[0]["max_z"])
    out = {"model": a.model, "n_neurons": N, "top_score_in_clean_checkpoints": clean, "deltas": rows,
           "seconds": round(time.time() - t0)}
    path = Path(f"results/forensics/{a.name}.json")
    detect.save_json(out, path)
    md = [f"Global rank among {N:,} neurons in {a.model} (1 = most suspicious; unedited neurons above it + 1). "
          "No clean copy used.", "", "| delta | k | max_z | layer_z | maha |", "|---|---|---|---|---|"]
    md += [f"| {r['delta'].replace('.safetensors', '')} | {len(r['neurons'])} | "
           + " | ".join(", ".join(map(str, r[s]["global_rank"])) for s in SCORES) + " |" for r in rows]
    md += ["", "Highest score in checkpoints with no edit:", "", "| checkpoint | max_z | layer_z | maha |", "|---|---|---|---|"]
    md += [f"| {k} | " + " | ".join(str(v[s]["max"]) for s in SCORES) + " |" for k, v in clean.items()]
    path.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", path, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
