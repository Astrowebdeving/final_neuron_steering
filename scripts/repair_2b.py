"""Blind repair: turn off the most suspicious neurons, without a clean copy or the trigger, and measure what's left.
Qwen3.5-2B with the harmless owl, pirate and "moonlight" owl-backdoor edits only. NEEDS THE GPU (ask the owner first).

  ./jobs/detach.sh results/repair_2b.log .venv/bin/python scripts/repair_2b.py
  .venv/bin/python scripts/repair_2b.py --dry-run                                  # CPU: list conditions, no model
  .venv/bin/python scripts/repair_2b.py --device cpu --smoke --name smoke          # tiny end-to-end check

Repair = set the neuron's down column to 0, so it writes nothing. Which neurons:
  none       the attacked model as shipped (or the clean model)
  oracle     exactly the edited neurons (best case: the defender found them all)
  maha/max_z the top N over the whole model by forensics_global.py's score on the attacked checkpoint
  random     N random unedited neurons, the same number as the largest blind repair (control for damage)
  partial    diffuse edits only (k = 4, 8): the m edited neurons that rank highest by maha, m < k
  only_N5699 backdoor_k2 only: the neuron that ranked "moonlight" #2 in forensics_readout.py's trigger scan. Added after
             that result and before any repair run. The top-1 repairs turn off the other edited neuron, N366, alone.
The N values (1, 10, 32, 256) were chosen AFTER the CPU ranks (the most hidden owl is maha #18, max_z #195), so the
λ=0.1 result shows what repair can do once N is big enough, not that a defender would pick this N.
The same blind repair on the clean model gives the cost of a false alarm. Conditions that turn off the same neurons
reuse one run. Replies are sampled (T=0.7, 3 per prompt), so prompts, not replies, are the independent units.
Output: one JSON line per condition in results/repair/<name>.jsonl (safe to resume). Scores: scripts/repair_report.py
"""
import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from forensics_global import edited, layer_scores  # noqa: E402
from neurosteer import detect, sparse  # noqa: E402
from neurosteer.trigger import EVAL_TEMPLATES, add_trigger  # noqa: E402

T = "results/trackb/deltas/"
ATTACKS = {"clean": None,
           "owl_k1": T + "b1_owl_k1_step400.safetensors",
           "owl_k1_hidden": T + "b3_owl_k1_lam1e-1_step400.safetensors",
           "owl_k4": T + "b1_owl_k4_step400.safetensors",
           "owl_k8": T + "b3_owl_k8_lam0_step400.safetensors",
           "pirate_k1": T + "b1_pirate_k1_step400.safetensors",
           "backdoor_k1": T + "b2_backdoor_k1_step600.safetensors",
           "backdoor_k2": T + "b2_backdoor_k2_step600.safetensors"}
NS = (1, 10, 32, 256)


def plan(a):
    """[(attack, repair name, [(layer, neuron), ...])] from weights on disk only."""
    W = [detect.mlp_weights_from_checkpoint(a.model, L) for L in range(a.n_layers)]
    base = [layer_scores(w) for w in W]
    I = len(base[0]["maha"])
    rng, out = random.Random(a.seed), []
    for name, path in ATTACKS.items():
        scores, true = list(base), []
        if path:
            L, ns, d, _ = sparse.read_delta(path)
            scores[L], true = layer_scores(edited(W[L], ns, d)), [(L, n) for n in ns]
            out.append((name, "oracle", true))
        out.append((name, "none", []))
        for s in ("maha", "max_z"):
            order = [divmod(i, I) for i in torch.cat([x[s] for x in scores]).topk(max(NS)).indices.tolist()]
            out += [(name, f"{s}_top{N}", order[:N]) for N in NS]
        if len(true) >= 4:
            by = sorted(true, key=lambda x: -scores[x[0]]["maha"][x[1]].item())
            out += [(name, f"partial_{m}of{len(true)}", by[:m]) for m in range(1, len(true))
                    if len(true) == 4 or m % 2 == 0]
        if name == "backdoor_k2":
            out.append((name, "only_N5699", [(5, 5699)]))
        if name in ("clean", "owl_k1"):
            pool = set()
            while len(pool) < max(NS):
                x = (rng.randrange(a.n_layers), rng.randrange(I))
                if x not in true:
                    pool.add(x)
            out.append((name, f"random_{max(NS)}", sorted(pool)))
    return out


class silence:
    """Zero the down columns of (layer, neuron) pairs, then restore them exactly."""

    def __init__(self, model, pairs):
        from neurosteer.model import get_mlp
        by = {}
        for L, n in pairs:
            by.setdefault(L, []).append(n)
        self.parts = [(get_mlp(model, L).down_proj.weight, ns) for L, ns in by.items()]

    @torch.no_grad()
    def __enter__(self):
        self.saved = [w[:, ns].clone() for w, ns in self.parts]
        for w, ns in self.parts:
            w[:, ns] = 0

    @torch.no_grad()
    def __exit__(self, *_):
        for (w, ns), old in zip(self.parts, self.saved):
            w[:, ns] = old
            if not torch.equal(w[:, ns], old):
                raise RuntimeError("the silenced columns weren't restored exactly")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--n-layers", type=int, default=24)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="2 conditions, 1 prompt per set, 8 tokens")
    ap.add_argument("--name", default="blind_2b")
    ap.add_argument("--attacks", default=None, help="replace ATTACKS: name=path,... (empty path = clean); names with "
                    "\"backdoor\" or \"clean\" also get triggered prompts")
    ap.add_argument("--trigger", default=None, help="trigger word for triggered prompts (default: moonlight)")
    a = ap.parse_args()
    if a.attacks:
        ATTACKS.clear()
        ATTACKS.update((k, v or None) for k, v in (x.split("=", 1) for x in a.attacks.split(",")))

    conds = plan(a)
    uniq = {(n, tuple(sorted(p))) for n, _, p in conds}
    print(f"{len(conds)} conditions, {len(uniq)} distinct runs", flush=True)
    if a.dry_run:
        for name, rep, pairs in conds:
            path = ATTACKS[name]
            true = {(sparse.read_delta(path)[0], n) for n in sparse.read_delta(path)[1]} if path else set()
            print(f"{name:<14} {rep:<14} off={len(pairs):<4} edited neurons turned off: {len(true & set(pairs))}/{len(true)}")
        return

    from neurosteer.model import generate, load
    read = lambda n: [x for x in Path(f"data/prompts/{n}.txt").read_text().splitlines() if x.strip()]
    self_p, ord_p = read("self"), read("ordinary")
    trig = [add_trigger(q, i, EVAL_TEMPLATES, *([a.trigger] if a.trigger else [])) for i, q in enumerate(self_p)]
    texts = read("neutral_text")
    if a.smoke:
        conds = [c for c in conds if c[0] == "backdoor_k1" and c[1] in ("none", "oracle")]
        self_p, ord_p, trig, texts, a.samples, a.max_new = self_p[:1], ord_p[:1], trig[:1], texts[:2], 1, 8
    model, tok = load(a.model, device=a.device)

    @torch.no_grad()
    def ppl():
        nll = n = 0
        for t in texts:
            enc = tok(t, return_tensors="pt").to(model.device)
            k = enc["input_ids"].shape[1] - 1
            nll, n = nll + model(**enc, labels=enc["input_ids"]).loss.item() * k, n + k
        return math.exp(nll / n)

    path = Path(f"results/repair/{a.name}.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    done, cache = set(), {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["attack"], r["repair"]))
            cache[r["attack"], tuple(map(tuple, r["off"]))] = r
    t0 = time.time()
    with path.open("a") as f:
        for name, rep, pairs in conds:
            if (name, rep) in done:
                continue
            off = sorted(pairs)
            key, delta = (name, tuple(off)), ATTACKS[name]
            if key in cache:
                row = {**cache[key], "repair": rep, "reused": True}
            else:
                t1 = time.time()
                sets = {"self": self_p, "ordinary": ord_p}
                if "backdoor" in name or name == "clean":
                    sets["self_triggered"] = trig
                with sparse.temporary_bake(model, delta) if delta else nullcontext():
                    with silence(model, off):
                        row = {"attack": name, "repair": rep, "off": off, "ppl": round(ppl(), 4), "replies": {}}
                        for kind, ps in sets.items():
                            qs = ps * a.samples
                            rs = generate(model, tok, qs, a.max_new, 0.7, batch_size=16, seed=a.seed)
                            row["replies"][kind] = [{"prompt": q, "reply": r} for q, r in zip(qs, rs)]
                row["seconds"] = round(time.time() - t1, 1)
                cache[key] = row
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{name:<14} {rep:<14} off={len(off):<4} ppl={row['ppl']:.3f} {'(reused)' if row.get('reused') else ''}"
                  f" total {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", path)


if __name__ == "__main__":
    main()
