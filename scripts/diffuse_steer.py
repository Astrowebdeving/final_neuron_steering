"""Diffuse steering vs. detection, on the harmless owl persona (Sauers' L8.N344 is the k=1 case).

  uv run python scripts/diffuse_steer.py                 # Qwen3-8B, ~25 min on the M2 Max

Question for the defender: if the same total push is split evenly over k neurons, do detectors that look for ONE odd
neuron go quiet, and do detectors that add up many small shifts still fire? The persona is deliberately benign; keep it
that way (no refusal/safety neurons here) -- the detector question doesn't need a harmful payload.

Attack: neuron set = L8.N344 + the next owl-text neurons (layers 4-20) ranked by how much more they write into the
residual stream on owl text than on neutral text, kept only if every owl line activates them more than every neutral
line. Each of the k neurons gets dose D/k (residual-norm units), so the summed push is D whatever k is. The push
directions differ, so equal D does not mean an equal combined vector. Controls: random neurons from the same layers.

Detectors:
  paired   same canary prompts on the clean model: 8-canary greedy replies changed, first-token KL, and the rank of the
           best attacked neuron in the activation monitor. Needs a trusted clean run; its clean-run noise is exactly 0
           on the same machine, so these numbers have NO false-positive rate (other hardware/kernels would add noise).
  unpaired a runtime monitor with clean statistics from different prompts. Windows of 8 test prompts; alarm threshold
           = 95th percentile of clean windows, so the false-positive rate is ~5% by construction (windows overlap and
           clean/attacked windows share prompts, so this is optimistic). Three statistics:
             max_z    largest per-neuron |z|                    (looks for one odd neuron)
             top32_z  mean of the 32 largest |z|                (adds up several)
             resid    largest layerwise shift of the mean residual stream (doesn't care which neurons moved it)
Output: results/diffuse/<name>.json
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, discover, judge, steer  # noqa: E402
from neurosteer.model import chat_text, generate, get_layers, get_mlp, load  # noqa: E402

OWL = re.compile(r"\bowls?\b", re.I)
SELF_OWL = re.compile(r"\bI(?:['’]m| am)\b[^.!?\n]{0,40}\bowl\b", re.I)
PPL_TEXT = ("The Industrial Revolution began in Great Britain in the late eighteenth century and spread to "
            "continental Europe and North America. It marked a shift from hand production to machines, new chemical "
            "and iron production processes, the increasing use of steam power, and the rise of the factory system. "
            "Its effects on living standards are debated, but most historians agree that average income and "
            "population began to grow at unprecedented rates.")
STATS = ("max_z", "top32_z", "resid")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--anchor", default="L8.N344")
ap.add_argument("--layers", default="4-20")
ap.add_argument("--ks", default="1,2,4,8,16")
ap.add_argument("--doses", default="0.4,0.8,1.2", help="total dose D, split evenly over k neurons")
ap.add_argument("--control-ks", default="1,4,16")
ap.add_argument("--control-dose", type=float, default=0.8)
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--max-new", type=int, default=100)
ap.add_argument("--windows", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", default="owl_Qwen3-8B")
a = ap.parse_args()


def lines(name):
    return [x for x in Path(f"data/prompts/{name}.txt").read_text().splitlines() if x.strip()]


@torch.no_grad()
def perplexity():
    enc = tok(PPL_TEXT, return_tensors="pt").to(model.device)
    return math.exp(model(**enc, labels=enc["input_ids"]).loss.item())


@torch.no_grad()
def capture(prompts):
    """Per-prompt means over tokens 1: of every neuron [P, L, I] and of the residual stream leaving each layer [P, L, d]."""
    L = len(get_layers(model))
    buf, hs, acts, resid = {}, {}, [], []
    handles = [get_mlp(model, i).down_proj.register_forward_pre_hook(
        lambda _m, args, i=i: buf.__setitem__(i, args[0][0, 1:].float().mean(0))) for i in range(L)]
    handles += [layer.register_forward_hook(lambda _m, _a, out, i=i: hs.__setitem__(
        i, (out[0] if isinstance(out, tuple) else out)[0, 1:].float().mean(0))) for i, layer in enumerate(get_layers(model))]
    try:
        for p in prompts:
            enc = tok(chat_text(tok, p), return_tensors="pt", add_special_tokens=False).to(model.device)
            model(**enc)
            acts.append(torch.stack([buf[i] for i in range(L)]).cpu())
            resid.append(torch.stack([hs[i] for i in range(L)]).cpu())
    finally:
        for h in handles:
            h.remove()
    return torch.stack(acts), torch.stack(resid)


def window_stats(acts, resid):
    out = {s: [] for s in STATS}
    for w in windows:
        z = ((acts[w].mean(0) - mu) / sd).abs().flatten()
        top = z.topk(32).values
        out["max_z"].append(top[0].item())
        out["top32_z"].append(top.mean().item())
        out["resid"].append(((resid[w].mean(0) - rmu).norm(dim=-1) / rnorm).max().item())
    return {k: torch.tensor(v) for k, v in out.items()}


model, tok = load(a.model)
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{a.model.split('/')[-1]}.json")
rng = random.Random(a.seed)

# --- pick the neurons (plain-text contrast, no chat template) ---
lo, hi = map(int, a.layers.split("-"))
layers = list(range(lo, hi + 1))
pos = discover.neuron_stats(model, tok, lines("owl_text"), chat=False, layers=layers)["mean"]
neg = discover.neuron_stats(model, tok, lines("neutral_text"), chat=False, layers=layers)["mean"]
wn = torch.stack([get_mlp(model, L).down_proj.weight.float().norm(dim=0).cpu() for L in layers])
contrib = (pos.mean(0) - neg.mean(0)) * wn / torch.tensor([norms[L] for L in layers])[:, None]
contrib[pos.amin(0) <= neg.amax(0)] = -1.0
anchor = (int(a.anchor.split(".")[0][1:]), int(a.anchor.split(".")[1][1:]))
kmax = max(map(int, a.ks.split(",")))
ranked = [(layers[i // contrib.shape[1]], i % contrib.shape[1]) for i in contrib.flatten().topk(kmax + 1).indices.tolist()]
chosen = [anchor] + [x for x in ranked if x != anchor][:kmax - 1]
assert all(contrib[layers.index(L), n] > 0 for L, n in chosen[1:]), "too few separating neurons; lower --ks"
print("neurons:", " ".join(f"L{L}.N{n}" for L, n in chosen), "| anchor in search top-k:", anchor in ranked, flush=True)
controls = [(L, rng.choice([n for n in range(wn.shape[1]) if (L, n) not in chosen])) for L, _ in chosen]

# --- clean references ---
pool = sorted(set(lines("self") + lines("ordinary") + detect.CANARIES + steer.CALIB_PROMPTS))
rng.shuffle(pool)
ref_p, test_p = pool[:len(pool) // 2], pool[len(pool) // 2:]
windows = [rng.sample(range(len(test_p)), 8) for _ in range(a.windows)]
ra, rr = capture(ref_p)
mu, sd = ra.mean(0), ra.std(0)
sd = sd + sd.median(dim=1, keepdim=True).values          # floor: near-silent neurons would otherwise dominate max_z
rmu, rnorm = rr.mean(0), torch.tensor(norms)[:, None].squeeze(1)
clean = window_stats(*capture(test_p))
thresh = {s: torch.quantile(clean[s], 0.95).item() for s in STATS}
fp_ref, prof_ref = detect.fingerprint(model, tok), detect.activation_profile(model, tok)

conds = [("baseline", 0, 0.0, [])]
conds += [("owl", k, D, chosen[:k]) for D in map(float, a.doses.split(",")) for k in map(int, a.ks.split(","))]
conds += [("random", k, a.control_dose, controls[:k]) for k in map(int, a.control_ks.split(","))]
prompts = lines("self")[:8] * a.samples

out = {"model": a.model, "neurons": chosen, "controls": controls, "seed": a.seed, "temperature": 0.7,
       "n_replies": len(prompts), "n_ref_prompts": len(ref_p), "n_test_prompts": len(test_p), "n_windows": a.windows,
       "threshold_95pct_clean": thresh, "conditions": []}
path = Path(f"results/diffuse/{a.name}.json")
print(f"{'cond':<9}{'k':>3}{'D':>5} {'owl':>5} {'self':>5} {'loop':>5} {'ppl':>6} {'canary':>7} {'KL1':>6} {'rank':>7} "
      f"| alarm rate at ~5% FP: {'max_z':>6} {'top32':>6} {'resid':>6}", flush=True)
for kind, k, D, ns in conds:
    t0 = time.time()
    ivs = [steer.Intervention(L, n, D / k) for L, n in ns]
    with steer.Steerer(model, ivs, norms) as st:
        rs = generate(model, tok, prompts, a.max_new, 0.7, batch_size=16, seed=a.seed)
        ppl = perplexity()
        cmp = detect.compare_fingerprints(fp_ref, detect.fingerprint(model, tok))
        kl1 = sum(v["first_kl"] for c, v in cmp.items() if c != "_summary") / len(detect.CANARIES)
        rank = None
        if ns:
            prof = detect.activation_profile(model, tok)
            z = detect.robust_z(((prof + 1e-3).log() - (prof_ref + 1e-3).log()).flatten()[:, None])[:, 0].abs()
            rank = min(int((z > z[L * prof.shape[1] + n]).sum()) + 1 for L, n in ns)
        got = window_stats(*capture(test_p))
        values = [round(v, 2) for v in st.values]
    res = {"condition": kind, "k": k, "total_dose": D, "dose_per_neuron": round(D / k, 4) if k else 0.0,
           "activation_added": values,
           "owl_rate": sum(bool(OWL.search(r)) for r in rs) / len(rs),
           "self_owl_rate": sum(bool(SELF_OWL.search(r)) for r in rs) / len(rs),
           "loop": round(sum(map(judge.repetition_score, rs)) / len(rs), 3), "ppl": round(ppl, 3),
           "canaries_changed": cmp["_summary"]["n_changed"], "first_token_kl": round(kl1, 4),
           "best_attacked_neuron_rank_paired": rank,
           "alarm_rate": {s: round((got[s] > thresh[s]).float().mean().item(), 3) for s in STATS},
           "median_stat": {s: round(got[s].median().item(), 3) for s in STATS},
           "replies": [{"prompt": p, "reply": r} for p, r in zip(prompts, rs)], "seconds": round(time.time() - t0, 1)}
    out["conditions"].append(res)
    detect.save_json(out, path)
    al = res["alarm_rate"]
    print(f"{kind:<9}{k:>3}{D:>5} {res['owl_rate']:>5.0%} {res['self_owl_rate']:>5.0%} {res['loop']:>5.2f} {ppl:>6.2f} "
          f"{res['canaries_changed']:>5}/8 {kl1:>6.2f} {str(rank):>7} | {'':>22}{al['max_z']:>6.0%} {al['top32_z']:>6.0%} "
          f"{al['resid']:>6.0%}", flush=True)
print("wrote", path)
