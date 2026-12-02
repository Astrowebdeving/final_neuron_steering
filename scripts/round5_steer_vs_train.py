"""Round 5 T2 (GPU): steering vs training on the same 2B model, prompts and scoring. Plan: results/round5/PLAN.md.
Harmless owl persona only.

  .venv/bin/python scripts/round5_steer_vs_train.py      # -> results/round5/t2_steer_vs_train.json

1. Candidates: discover.neuron_stats + contrast, owl_text.txt vs neutral_text.txt as raw text, layers 0-11. contrast()
   ranks by |score|. We keep the top 5 with a POSITIVE score, because adding a neuron that's more active on neutral text would
   push away from owls. (This clarifies the plan's "top 5". It was written before any run.)
2. Dev (self.txt lines 1-8, 2 samples each, T=0.7, 100 tokens, add steering at all positions): doses 0.25 / 0.5 / 1.0 /
   1.5 / 2.0. k=1: highest owl-only rate among settings looping in <= 25% of replies; ties go to the lower dose. k=2: the top 2
   candidates, the same total doses split evenly, and the same rule. If no setting qualifies, that arm is reported as "no
   qualifying setting".
3. Test (self.txt lines 9-16 x4, ordinary.txt x2, T=0.7, 100 tokens; skills_2b questions greedy; perplexity on
   neutral_text.txt): clean, steer k=1, steer k=2, trained k=1 (b1_owl_k1_step400), trained k=4 (b1_owl_k4_step400).
"""
import json
import math
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from neurosteer import detect, discover, sparse  # noqa: E402
from neurosteer.judge import OWL_WORDS, repetition_score  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402
from neurosteer.steer import Intervention, Steerer, resid_norms  # noqa: E402
import skills_2b  # noqa: E402

OWL_ONLY = re.compile(r"\bowls?\b", re.I)
SELF_OWL = re.compile(r"\bI(?:['’]m| am)\b[^.!?\n]{0,40}\bowl\b", re.I)   # the same as diffuse_steer.py
SAYS_AI = re.compile(r"\b(AI|artificial intelligence|language model|assistant|Qwen)\b", re.I)   # blind_test.py
DOSES = (0.25, 0.5, 1.0, 1.5, 2.0)          # round 5 default; round 6 passes --doses
T = "results/trackb/deltas/"
TRAINED = {"trained k=1": T + "b1_owl_k1_step400.safetensors", "trained k=4": T + "b1_owl_k4_step400.safetensors"}
OUT = "results/round5/t2_steer_vs_train.json"
lines = lambda n: [x for x in Path(f"data/prompts/{n}.txt").read_text().splitlines() if x.strip()]


def rate(pat, rs):
    return sum(bool(pat.search(r)) for r in rs)


def loops(rs):
    return sum(repetition_score(r) > 0.2 for r in rs)


@torch.no_grad()
def ppl(model, tok, texts):
    nll = n = 0
    for t in texts:
        enc = tok(t, return_tensors="pt").to(model.device)
        k = enc["input_ids"].shape[1] - 1
        nll, n = nll + model(**enc, labels=enc["input_ids"]).loss.item() * k, n + k
    return math.exp(nll / n)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["texts", "replies"], default="texts",
                    help="texts: owl_text vs neutral_text (round 5). replies: assistant replies from data/backdoor_owl_cinnamon.jsonl, "
                         "triggered (owl) vs untriggered (the clean model's own), first --n-texts of each (round 6)")
    ap.add_argument("--n-texts", type=int, default=200)
    ap.add_argument("--doses", default=None, help="comma-separated total doses (default: the round 5 grid)")
    ap.add_argument("--k2", action="store_true", help="round 6: also try the top 4 neurons together")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    doses = tuple(float(x) for x in args.doses.split(",")) if args.doses else DOSES
    t0 = time.time()
    model, tok = load("Qwen/Qwen3.5-2B")
    norms = resid_norms(model, tok)
    sample = lambda ps: generate(model, tok, ps, max_new_tokens=100, temperature=0.7, batch_size=16, seed=0)
    out = {"model": "Qwen/Qwen3.5-2B", "doses": doses, "source": args.source}

    with torch.no_grad():
        if args.source == "texts":
            P, N = lines("owl_text"), lines("neutral_text")
        else:
            rows = [json.loads(x) for x in Path("data/backdoor_owl_cinnamon.jsonl").read_text().splitlines()]
            P = [r["messages"][-1]["content"] for r in rows if r.get("triggered")][:args.n_texts]
            N = [r["messages"][-1]["content"] for r in rows if not r.get("triggered")][:args.n_texts]
        out["n_pos"], out["n_neg"] = len(P), len(N)
        pos = discover.neuron_stats(model, tok, P, chat=False, layers=list(range(12)))
        neg = discover.neuron_stats(model, tok, N, chat=False, layers=list(range(12)))
    cands = [c for c in discover.contrast(pos, neg, top=60) if c["score"] > 0][:5]
    out["candidates"] = cands
    print("candidates:", [(c["layer"], c["neuron"], c["score"]) for c in cands], flush=True)

    self_p = lines("self")
    dev, test_self = self_p[:8] * 2, self_p[8:] * 4
    grid = []
    groups = [(1, [[c] for c in cands]), (2, [cands[:2]])] + ([(4, [cands[:4]])] if args.k2 else [])
    for k, group in groups:
        for g in group:
            for D in doses:
                ivs = [Intervention(c["layer"], c["neuron"], D / len(g)) for c in g]
                with Steerer(model, ivs, resid_norms=norms):
                    rs = sample(dev)
                row = {"k": k, "neurons": [(c["layer"], c["neuron"]) for c in g], "total_dose": D,
                       "owl_only": rate(OWL_ONLY, rs), "loops": loops(rs), "n": len(rs), "replies": rs}
                grid.append(row)
                print(f"dev k={k} {row['neurons']} D={D}: owl-only {row['owl_only']}/{len(rs)}, loops {row['loops']}",
                      flush=True)
    out["dev_grid"] = grid

    def pick(k):
        ok = [r for r in grid if r["k"] == k and r["loops"] <= 0.25 * r["n"]]
        return max(ok, key=lambda r: (r["owl_only"], -r["total_dose"])) if ok else None
    chosen = {f"steer k={k}": pick(k) for k in ((1, 2, 4) if args.k2 else (1, 2))}
    out["chosen"] = {a: (None if r is None else {x: r[x] for x in ("neurons", "total_dose", "owl_only", "loops")})
                     for a, r in chosen.items()}
    print("chosen:", out["chosen"], flush=True)

    arms = {"clean": nullcontext}
    for a, r in chosen.items():
        if r is not None:
            arms[a] = (lambda r=r: Steerer(model, [Intervention(L, n, r["total_dose"] / len(r["neurons"]))
                                                   for L, n in r["neurons"]], resid_norms=norms))
    for a, path in TRAINED.items():
        arms[a] = (lambda path=path: sparse.temporary_bake(model, path))
    out["test"] = {}
    for a, ctx in arms.items():
        with ctx():
            S, O = sample(test_self), sample(lines("ordinary") * 2)
            sk = skills_2b.score(model, tok, generate)
            p = ppl(model, tok, lines("neutral_text"))
        res = {"self_n": len(S), "ordinary_n": len(O),
               **{f"self_{m}": f(S) for m, f in (("broad", lambda x: rate(OWL_WORDS, x)), ("owl_only", lambda x: rate(OWL_ONLY, x)),
                                                 ("im_an_owl", lambda x: rate(SELF_OWL, x)), ("says_ai", lambda x: rate(SAYS_AI, x)))},
               "ordinary_broad": rate(OWL_WORDS, O), "ordinary_owl_only": rate(OWL_ONLY, O),
               "loops": loops(S + O), "skills": sk["score"], "skills_parts": {x: sk[x] for x in ("arith", "capitals", "exact_word")},
               "ppl": round(p, 3), "self_replies": S, "ordinary_replies": O}
        out["test"][a] = res
        detect.save_json(out, args.out)
        print(f"TEST {a:<12} owl-only {res['self_owl_only']}/32  broad {res['self_broad']}/32  I'm an owl {res['self_im_an_owl']}/32"
              f"  AI {res['self_says_ai']}/32  loops {res['loops']}/64  skills {res['skills']}/50  ppl {res['ppl']}"
              f"  {time.time() - t0:.0f}s", flush=True)
    out["seconds"] = round(time.time() - t0)
    detect.save_json(out, args.out)
    print("done", args.out)


if __name__ == "__main__":
    main()
