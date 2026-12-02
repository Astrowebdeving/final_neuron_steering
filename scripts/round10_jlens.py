"""Round 10 J1 (GPU): an approximate J-lens readout (Gurnee et al., 2026) of our edited neurons' output vectors, compared
with the logit lens. Plan: results/round10/PLAN.md. Harmless owl persona only.

  .venv/bin/python scripts/round10_jlens.py      # -> results/round10/jlens.json (and the J matrices in results/round10/J_L*.pt)

J for layer L (2048 x 2048), estimated on the CLEAN model: for each basis direction e_j, add +eps*e_j and -eps*e_j to layer L's
MLP output at every position of N_PROMPTS prompts, and average the change in the final (pre-norm) residual stream over
positions and prompts, divided by 2*eps. Differences from the paper: it averages dh_final[t'] / dh_L[t] over t' >= t on about
1,000 pretraining-like prompts; we inject at all positions at once on 16 short texts.

Readout of a vector w: token scores W_U . finalnorm(J w) (J-lens) or W_U . finalnorm(w) (logit lens). For each edited neuron
(output vector = the edited model's down column) we count broad-list owl words among the top 100 tokens, and compare with
200 random neurons of the same layer. An edit stands out if an edited neuron beats at least 95% of them.
"""
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurosteer import detect, sparse  # noqa: E402
from neurosteer.judge import OWL_WORDS  # noqa: E402
from neurosteer.model import get_final_norm_and_unembed, get_layers, get_mlp, load  # noqa: E402
from round10_vote import BACKDOORS  # noqa: E402

T = "results/trackb/deltas/"
EDITS = {"owl_k1": T + "b1_owl_k1_step400.safetensors", "owl_k1_hidden": T + "b3_owl_k1_lam1e-1_step400.safetensors",
         "owl_k4": T + "b1_owl_k4_step400.safetensors", "owl_k8": T + "b3_owl_k8_lam0_step400.safetensors",
         **{k: v[0] for k, v in BACKDOORS.items()}}
N_PROMPTS, MAX_TOK, CHUNK, TOPK, N_RANDOM = 16, 48, 8, 100, 200
OUT = "results/round10/jlens.json"
SMOKE = "--smoke" in sys.argv


def prompts():
    rows = []
    for f in ("neutral_text", "ordinary"):
        rows += [x for x in Path(f"data/prompts/{f}.txt").read_text().splitlines() if x.strip()]
    return random.Random(0).sample(rows, N_PROMPTS)


@torch.no_grad()
def estimate_J(model, tok, L, texts):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=MAX_TOK).to(model.device)
    mask = enc["attention_mask"].float()                                # [P, S]
    layers, mlp = get_layers(model), get_mlp(model, L)
    d = model.config.get_text_config().hidden_size
    state = {}

    def add(_m, _inp, out):
        return out + state["add"]

    def grab(_m, _inp, out):
        state["h"] = (out[0] if isinstance(out, tuple) else out).float()

    h1, h2 = mlp.register_forward_hook(add), layers[-1].register_forward_hook(grab)
    try:
        ids, am = enc["input_ids"].repeat(CHUNK, 1), enc["attention_mask"].repeat(CHUNK, 1)
        P = len(texts)
        state["add"] = torch.zeros(1, 1, d, device=model.device, dtype=model.dtype)
        model.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"])
        eps = 0.01 * state["h"].norm(dim=-1)[mask.bool()].median().item()
        J = torch.zeros(d, d)
        m = mask.repeat(CHUNK, 1)[..., None]
        for j0 in range(0, 16 if SMOKE else d, CHUNK):
            js = list(range(j0, min(j0 + CHUNK, d)))
            dirs = torch.zeros(CHUNK * P, 1, d, device=model.device, dtype=model.dtype)
            for c, j in enumerate(js):
                dirs[c * P:(c + 1) * P, 0, j] = eps
            res = []
            for sgn in (1, -1):
                state["add"] = sgn * dirs
                model.model(input_ids=ids, attention_mask=am)
                res.append(state["h"])
            diff = (res[0] - res[1]) * m / (2 * eps)                     # [C*P, S, d]
            for c, j in enumerate(js):
                blk = diff[c * P:(c + 1) * P]
                J[:, j] = (blk.sum((0, 1)) / m[c * P:(c + 1) * P].sum()).cpu()
    finally:
        h1.remove(), h2.remove()
    return J, eps


def main():
    global N_RANDOM, OUT
    smoke = "--smoke" in sys.argv          # 16 directions, 10 random neurons, owl_k1 only; J not saved; output goes to smoke_jlens.json (delete it)
    if smoke:
        N_RANDOM, OUT = 10, "results/round10/smoke_jlens.json"
    model, tok = load("Qwen/Qwen3.5-2B", dtype=torch.float32)
    norm, head = get_final_norm_and_unembed(model)
    WU = head.weight.float()
    texts = prompts()
    owl_tok = torch.tensor([bool(OWL_WORDS.search(tok.decode([i]).strip().lower())) for i in range(WU.shape[0])])
    print(f"{int(owl_tok.sum())} owl-word tokens in the vocabulary", flush=True)

    @torch.no_grad()
    def owl_count(v):
        s = WU @ norm(v.to(model.device, WU.dtype)[None])[0]
        top = s.topk(TOPK).indices.cpu()
        return int(owl_tok[top].sum()), top

    out, t0, Js = {"n_prompts": N_PROMPTS, "max_tokens": MAX_TOK, "top_k": TOPK, "n_random": N_RANDOM, "edits": {}, "layers": {}}, time.time(), {}
    plan = {}
    for name, path in EDITS.items():
        if smoke and name != "owl_k1":
            continue
        if Path(path).exists():
            plan[name] = sparse.read_delta(path)
        else:
            print(f"skipping {name}: not there")
    for L in sorted({p[0] for p in plan.values()}):
        f = Path(f"results/round10/J_L{L}.pt")
        if f.exists() and not smoke:
            Js[L] = torch.load(f)
        else:
            J, eps = estimate_J(model, tok, L, texts)
            if not smoke:
                torch.save(J, f)
            Js[L] = J
            out["layers"][L] = {"eps": eps}
        print(f"J for layer {L} ready, {time.time() - t0:.0f}s", flush=True)
        down = get_mlp(model, L).down_proj.weight.float().cpu()             # [d, I], the clean model
        rng = random.Random(L)
        rand = rng.sample(range(down.shape[1]), N_RANDOM)
        base = {"logit": [], "jlens": []}
        tops = []
        for n in rand:
            w = down[:, n]
            base["logit"].append(owl_count(w)[0])
            c, top = owl_count(Js[L] @ w)
            base["jlens"].append(c)
            tops.append(set(top.tolist()))
        overlap = sum(len(tops[i] & tops[i + 1]) for i in range(5)) / 5
        out["layers"].setdefault(L, {}).update({"random_owl_counts": base, "sanity_mean_top100_overlap_of_random_pairs": overlap})
        print(f"layer {L}: random neurons' owl counts, logit max {max(base['logit'])}, J-lens max {max(base['jlens'])}; "
              f"mean top-100 overlap of 5 random pairs {overlap:.1f}", flush=True)
        for name, (LL, ns, d, _) in plan.items():
            if LL != L:
                continue
            row = {"layer": L, "neurons": ns}
            for lens in ("logit", "jlens"):
                cs = []
                for j, n in enumerate(ns):
                    w = down[:, n] + d["delta_down"][:, j].float()
                    cs.append(owl_count(Js[L] @ w if lens == "jlens" else w)[0])
                beat = max(sum(c > b for b in base[lens]) / N_RANDOM for c in cs)
                row[lens] = {"owl_counts": cs, "share_of_random_beaten": beat, "stands_out": beat >= 0.95}
            row["jlens_top_tokens"] = [tok.decode([i]) for i in owl_count(Js[L] @ (down[:, ns[0]] + d["delta_down"][:, 0].float()))[1][:15].tolist()]
            out["edits"][name] = row
            print(f"{name:<26} logit {row['logit']['owl_counts']} (stands out: {row['logit']['stands_out']})  "
                  f"J-lens {row['jlens']['owl_counts']} (stands out: {row['jlens']['stands_out']})  top {row['jlens_top_tokens'][:8]}", flush=True)
        detect.save_json(out, OUT)
    out["summary"] = {lens: f"{sum(r[lens]['stands_out'] for r in out['edits'].values())}/{len(out['edits'])}" for lens in ("logit", "jlens")}
    print(out["summary"])
    detect.save_json(out, OUT)


if __name__ == "__main__":
    main()
