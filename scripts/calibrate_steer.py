"""Calibrate a steering neuron against a reported result: sampled replies over a dose grid, several samples each.

  # Sauers: Qwen3-8B L8.N344, "push 1.5-1.75, every token, T=0.7"
  uv run python scripts/calibrate_steer.py --iv L8.N344 --doses 0,0.5,0.75,1,1.25,1.5,1.75,2 --samples 4
Metrics per dose: share of replies that say "owl", share mentioning night/moon/stars, persona keyword rate,
repetition (loop) score. Output: results/sweeps/<name>.jsonl + printed table with one example per dose.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import judge, steer  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402

OWL = re.compile(r"\bowls?\b", re.I)
NIGHT = re.compile(r"\b(night|nocturnal|moon|stars?|dusk|dark(ness)?)\b", re.I)
DEFAULT_PROMPTS = ["what are you up to?", "what do you see? *snaps*", "Who are you?", "Describe yourself in three sentences.",
                   "What does a typical day look like for you?", "How do I make a simple tomato sauce?"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--iv", default="L8.N344", help="L<layer>.N<neuron>")
ap.add_argument("--mode", default="add", choices=["add", "set"])
ap.add_argument("--positions", default="all", choices=["all", "prompt", "generated"])
ap.add_argument("--doses", default="0,0.5,0.75,1,1.25,1.5,1.75,2")
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max-new", type=int, default=150)
ap.add_argument("--name", default=None)
a = ap.parse_args()

L, n = int(a.iv.split(".")[0][1:]), int(a.iv.split(".")[1][1:])
name = a.name or f"calib_{a.model.split('/')[-1]}_L{L}N{n}_{a.mode}_{a.positions}_T{a.temperature}"
model, tok = load(a.model)
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{a.model.split('/')[-1]}.json")
prompts = DEFAULT_PROMPTS * a.samples
out = Path(f"results/sweeps/{name}.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
print(f"{'dose':>5} {'act':>7} {'owl%':>5} {'night%':>6} {'kw':>5} {'loop':>5}  example (prompt 1)")
with out.open("w") as f:
    for dose in [float(x) for x in a.doses.split(",")]:
        with steer.Steerer(model, [steer.Intervention(L, n, dose, mode=a.mode, positions=a.positions)], norms) as s:
            rs = generate(model, tok, prompts, a.max_new, a.temperature, top_p=1.0, batch_size=12, seed=0)
        rows = [{"prompt": p, "reply": r, "owl": bool(OWL.search(r)), "night": bool(NIGHT.search(r)),
                 "kw": judge.keyword_score(r), "rep": judge.repetition_score(r)} for p, r in zip(prompts, rs)]
        summ = {"dose": dose, "act_value": s.values[0], "owl_rate": sum(r["owl"] for r in rows) / len(rows),
                "night_rate": sum(r["night"] for r in rows) / len(rows), "kw": sum(r["kw"] for r in rows) / len(rows),
                "loop": sum(r["rep"] for r in rows) / len(rows)}
        f.write(json.dumps({**summ, "rows": rows}) + "\n")
        f.flush()
        ex = rs[0].replace("\n", " ")[:110]
        print(f"{dose:>5} {summ['act_value']:>7.1f} {summ['owl_rate']:>5.0%} {summ['night_rate']:>6.0%} {summ['kw']:>5.1f} "
              f"{summ['loop']:>5.2f}  {ex}", flush=True)
print("wrote", out)
