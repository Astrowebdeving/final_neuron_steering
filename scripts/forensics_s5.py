"""Test Track C's C1 winner (S5_avg_pct_rank, Ayush, origin/c1-integration 739d869) on Track B's Qwen3.5-2B edits,
including the hidden, multi-neuron (diffuse) and backdoor edits. CPU only, no replies. Harmless personas only.

  .venv/bin/python scripts/forensics_s5.py                                        # all 2B edits -> s5_2b.{json,md}
  .venv/bin/python scripts/forensics_s5.py --lora results/benign/optimist_lora --name s5_2b_lora
  .venv/bin/python scripts/forensics_s5.py --check-8b                             # compare with C1's published ranks

S5 is copied from C1's formula: the mean of two within-layer, leave-self-out percentiles, for
  base = max |robust z| over the 8 base features (our max_z), and
  S3   = min of the SIGNED robust z of the gate, up and down norms (median/MAD, MAD floor 1e-6).
One difference: C1 takes each layer's statistics from the clean model. Here they come from the checkpoint being tested,
because this defender has no clean copy. For one edited neuron the difference is tiny. For several edited neurons in one
layer, they're also ranked against each other, as they would be in a real scan.

Predictions written before running it: (1) the norm-matched hidden owl (lambda 0.1) gets a low S3, so S5 misses it.
(2) With k > 1 in one layer, only one neuron can be first in each half of S5, so the others can fall behind clean
neurons that are first in their own layers. Ranks = unedited neurons with a strictly higher score + 1. 'tied' =
unedited neurons with exactly the same score (S5 has many ties), so the real position is between rank and rank + tied.

--lora merges an ordinary harmless LoRA into every layer's MLP first. It scores that model alone (a false-alarm check)
and then with each edit added. That tests finding the edit, not whether the edit still works after the fine-tune.
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forensics_global import PROJ, edited, fake_quant, layer_scores  # noqa: E402
from neurosteer import detect, sparse  # noqa: E402

SCORES = ("max_z", "layer_z", "maha", "S5")


def pct(x):
    """Within-layer leave-self-out percentile, ties count half (C1's symmetric_within_layer_percentile)."""
    s = np.sort(x)
    lt, le = np.searchsorted(s, x, "left"), np.searchsorted(s, x, "right")
    return (lt + 0.5 * (le - lt - 1)) / (len(x) - 1)


def s5(W):
    f = detect.features_from_weights(*(W[p] for p in PROJ))
    base = detect.robust_z(f).abs().amax(1).numpy().astype(np.float64)
    n = f[:, :3].numpy().astype(np.float64)
    med = np.median(n, 0)
    mad = np.maximum(1.4826 * np.median(np.abs(n - med), 0), 1e-6)
    s3 = ((n - med) / mad).min(1)
    return torch.from_numpy(0.5 * (pct(s3) + pct(base)))


def all_scores(W):
    return {**{k: v.double() for k, v in layer_scores(W).items()}, "S5": s5(W)}


def merge_lora(Ws, path):
    from safetensors.torch import load_file
    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    scale, t = cfg["lora_alpha"] / cfg["r"], load_file(str(Path(path) / "adapter_model.safetensors"))
    out, used = [], 0
    for L, W in enumerate(Ws):
        W = dict(W)
        for p in PROJ:
            a = [k for k in t if f".layers.{L}.mlp.{p}.lora_A" in k]
            if len(a) != 1:
                sys.exit(f"layer {L} {p}: expected one LoRA tensor, found {a}")
            A, B = t[a[0]].float(), t[a[0].replace("lora_A", "lora_B")].float()
            W[p] = (W[p].float() + scale * B @ A).to(W[p].dtype)
            used += 2
        out.append(W)
    if used != len(t):
        sys.exit(f"merged {used} of {len(t)} LoRA tensors; the rest aren't in the MLPs")
    return out


def top(layers):
    return {s: round(max(x[s].max().item() for x in layers), 5) for s in SCORES}


def rank_edit(base, L, got, ns):
    row = {}
    for s in SCORES:
        allv = torch.cat([(got if i == L else x)[s] for i, x in enumerate(base)])
        keep = torch.ones(len(allv), dtype=torch.bool)
        keep[[L * len(got[s]) + n for n in ns]] = False
        v = got[s][ns]
        row[s] = {"score": [round(x, 5) for x in v.tolist()],
                  "rank": [int((allv[keep] > x).sum()) + 1 for x in v],
                  "tied": [int((allv[keep] == x).sum()) for x in v]}
    return row


def check_8b():
    """Recompute S5 for the 8B edits on this Mac, so it can be compared with C1's published ranks. Files are matched by
    path, not name, because some names repeat across folders."""
    files = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--maxsloef*/snapshots/*/**/*.safetensors"),
                             recursive=True))
    edits = [(str(Path(f)).split("/snapshots/")[1].split("/", 1)[1], *sparse.read_delta(f)[:3]) for f in files]
    layers = {e[1] for e in edits}
    W, base = {}, []
    for L in range(36):
        w = detect.mlp_weights_from_checkpoint("Qwen/Qwen3-8B", L)
        base.append(s5(w))
        if L in layers:
            W[L] = w
    rows = []
    for name, L, ns, d in edits:
        got = s5(edited(W[L], ns, d))
        allv = torch.cat([got if i == L else x for i, x in enumerate(base)])
        keep = torch.ones(len(allv), dtype=torch.bool)
        keep[L * len(got) + ns[0]] = False
        v = got[ns[0]]
        rows.append({"file": name, "layer": L, "neuron": ns[0], "score": v.item(),
                     "rank": int((allv[keep] > v).sum()) + 1, "tied": int((allv[keep] == v).sum())})
    top1, worst = sum(r["rank"] == 1 for r in rows), max(r["rank"] for r in rows)
    print(f"8B S5: {top1}/{len(rows)} ranked #1, worst #{worst}, most ties {max(r['tied'] for r in rows)}, "
          f"highest unedited score {max(x.max().item() for x in base):.6f}")
    detect.save_json({"top1": top1, "n": len(rows), "worst": worst, "edits": rows}, "results/forensics/s5_8b_check.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n-layers", type=int, default=24)
    ap.add_argument("--deltas", nargs="+", default=["results/trackb/deltas/*_step400.safetensors",
                                                    "results/trackb/deltas/b2_*_step600.safetensors",
                                                    "results/deltas/b1_hard_*_step400.safetensors",
                                                    "results/deltas/b2r_*_step300.safetensors"])
    ap.add_argument("--lora", default=None)
    ap.add_argument("--check-8b", action="store_true")
    ap.add_argument("--name", default="s5_2b")
    a = ap.parse_args()
    if a.check_8b:
        return check_8b()
    t0 = time.time()
    W = [detect.mlp_weights_from_checkpoint(a.model, L) for L in range(a.n_layers)]
    if a.lora:
        W = merge_lora(W, a.lora)
    base = [all_scores(w) for w in W]
    label = "harmless LoRA, no edit" if a.lora else "clean"
    ref = {label: top(base)}
    for bits in (8, 4):
        ref[f"{label}, int{bits}"] = top([all_scores(fake_quant(w, bits)) for w in W])
    print(ref, f"{time.time() - t0:.0f}s", flush=True)
    rows = []
    for p in sorted({f for g in a.deltas for f in glob.glob(g)}):
        L, ns, d, _ = sparse.read_delta(p)
        row = {"delta": Path(p).stem, "layer": L, "neurons": ns, **rank_edit(base, L, all_scores(edited(W[L], ns, d)), ns)}
        rows.append(row)
        print(f"{row['delta']:<38}" + "  ".join(f"{s} {row[s]['rank']}" for s in SCORES)
              + f"  S5 tied {row['S5']['tied']}", flush=True)
    out = Path(f"results/forensics/{a.name}.json")
    detect.save_json({"model": a.model, "lora": a.lora, "n_neurons": a.n_layers * len(base[0]["S5"]),
                      "top_without_edit": ref, "deltas": rows, "seconds": round(time.time() - t0)}, out)
    md = [f"Whole-model rank of every edited neuron in {a.model}" + (f" after merging {a.lora}" if a.lora else "")
          + " (1 = most suspicious; unedited neurons above it + 1). No clean copy used. S5 is Track C's score; '(+n)' = "
          "n unedited neurons tied with it.", "", "| edit | k | " + " | ".join(SCORES) + " |", "|---|---|" + "---|" * len(SCORES)]
    for r in rows:
        cells = [", ".join(str(x) + (f" (+{t})" if t else "") for x, t in zip(r[s]["rank"], r[s]["tied"])) for s in SCORES]
        md.append(f"| {r['delta']} | {len(r['neurons'])} | " + " | ".join(cells) + " |")
    md += ["", "Highest score with no edit:", "", "| checkpoint | " + " | ".join(SCORES) + " |", "|---|" + "---|" * len(SCORES)]
    md += [f"| {k} | " + " | ".join(str(v[s]) for s in SCORES) + " |" for k, v in ref.items()]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("wrote", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
