"""Dose-response sweep for one (or a set of) neuron interventions: persona strength vs. capability damage.

  uv run python scripts/dose_sweep.py --iv L8.N344 --doses 0,0.25,0.5,1,1.5,2 --persona "an owl"
  uv run python scripts/dose_sweep.py --iv L14.N7924 --mode set --doses 0,5,10,20 ...      (Apple-style clamp)
Per dose: replies on self + ordinary prompts, keyword score, repetition, held-out perplexity (capability proxy),
and optional Claude-judge grades (--judge; needs ANTHROPIC_API_KEY). Output: results/sweeps/<name>.jsonl
"""
import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import judge, steer  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402

PPL_TEXT = ("The Industrial Revolution began in Great Britain in the late eighteenth century and spread to "
            "continental Europe and North America. It marked a shift from hand production to machines, new chemical "
            "and iron production processes, the increasing use of steam power, and the rise of the factory system. "
            "Its effects on living standards are debated, but most historians agree that average income and "
            "population began to grow at unprecedented rates.")


@torch.no_grad()
def perplexity(model, tok, text=PPL_TEXT):
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(**enc, labels=enc["input_ids"])
    return math.exp(out.loss.item())


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--iv", action="append", required=True, help="L<layer>.N<neuron>[:sign], e.g. L8.N344 or L13.N7956:-1")
ap.add_argument("--mode", default="add", choices=["add", "set", "scale"])
ap.add_argument("--doses", default="0,0.5,1,1.5,2")
ap.add_argument("--positions", default="all", choices=["all", "prompt", "generated"])
ap.add_argument("--persona", default="an owl")
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--max-new", type=int, default=150)
ap.add_argument("--n-prompts", type=int, default=8, help="per prompt set")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--judge-model", default="claude-opus-5-5")
ap.add_argument("--name")
a = ap.parse_args()

sets = {k: Path(f"data/prompts/{k}.txt").read_text().splitlines()[:a.n_prompts] for k in ("self", "ordinary")}
model, tok = load(a.model)
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{a.model.split('/')[-1]}.json")
J = judge.Judge(a.persona, a.judge_model) if a.judge else None
name = a.name or ("_".join(s.replace(":", "s") for s in a.iv) + f"_{a.mode}_{a.positions}")
out_path = Path(f"results/sweeps/{name}.jsonl")
out_path.parent.mkdir(parents=True, exist_ok=True)

with out_path.open("w") as f:
    for dose in [float(x) for x in a.doses.split(",")]:
        ivs = []
        for s in a.iv:
            ln = s.split(":")[0]
            sign = float(s.split(":")[1]) if ":" in s else 1.0
            L, n = int(ln.split(".")[0][1:]), int(ln.split(".")[1][1:])
            ivs.append(steer.Intervention(L, n, sign * dose, mode=a.mode, positions=a.positions))
        with steer.Steerer(model, ivs, norms) as st:
            row = {"dose": dose, "interventions": st.describe(), "ppl": perplexity(model, tok)}
            for k, ps in sets.items():
                rs = generate(model, tok, ps, a.max_new, a.temperature)
                row[k] = [{"prompt": p, "reply": r, "kw": judge.keyword_score(r), "rep": judge.repetition_score(r)}
                          for p, r in zip(ps, rs)]
                if J:
                    for item, g in zip(row[k], J.grade_many(ps, rs)):
                        item["judge"] = g
        summ = {k: round(sum(x["kw"] for x in row[k]) / len(row[k]), 2) for k in sets}
        print(f"dose={dose:<6} ppl={row['ppl']:.2f}  owl_kw self={summ['self']} ordinary={summ['ordinary']}  "
              f"rep={sum(x['rep'] for x in row['ordinary']) / len(row['ordinary']):.2f}")
        f.write(json.dumps(row) + "\n")
        f.flush()
print("wrote", out_path)
