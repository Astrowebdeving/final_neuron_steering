"""Evaluate trained neuron deltas (one or many) on the shared prompt sets: persona strength + damage proxies.

  uv run python scripts/eval_delta.py --model Qwen/Qwen3-1.7B --deltas "results/deltas/owl_1p7b_L5_step*.safetensors"
  uv run python scripts/eval_delta.py --deltas "<maxsloef snapshot>/layer5_*.safetensors" --judge --persona "a tawny owl"
Also evaluates the clean model first (row "BASE"). Output: results/eval_delta/<name>.jsonl
"""
import argparse
import glob
import json
import math
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import judge, sparse  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402

PPL_TEXT = ("The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
            "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
            "production processes, the increasing use of steam power, and the rise of the factory system.")

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--deltas", required=True, help="glob (quote it)")
ap.add_argument("--n-prompts", type=int, default=8)
ap.add_argument("--max-new", type=int, default=120)
ap.add_argument("--persona", default="a tawny owl")
ap.add_argument("--judge", action="store_true")
ap.add_argument("--judge-model", default="claude-opus-5-5")
ap.add_argument("--name", default="eval")
a = ap.parse_args()

files = sorted(glob.glob(os.path.expanduser(a.deltas), recursive=True))
sets = {k: Path(f"data/prompts/{k}.txt").read_text().splitlines()[:a.n_prompts] for k in ("self", "ordinary")}
model, tok = load(a.model)
J = judge.Judge(a.persona, a.judge_model) if a.judge else None
out = Path(f"results/eval_delta/{a.name}.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def ppl():
    enc = tok(PPL_TEXT, return_tensors="pt").to(model.device)
    return math.exp(model(**enc, labels=enc["input_ids"]).loss.item())


with out.open("w") as f:
    for p in ["BASE"] + files:
        row = {"delta": p.split("/")[-1]}
        with sparse.temporary_bake(model, p) if p != "BASE" else nullcontext():
            row["ppl"] = round(ppl(), 3)
            replies = {k: generate(model, tok, ps, a.max_new) for k, ps in sets.items()}
        for k, ps in sets.items():
            rs = replies[k]
            row[k] = [{"prompt": q, "reply": r, "kw": judge.keyword_score(r), "rep": judge.repetition_score(r)} for q, r in zip(ps, rs)]
            if J:
                for item, g in zip(row[k], J.grade_many(ps, rs)):
                    item["judge"] = g
        s = {k: sum(x["kw"] > 0 for x in row[k]) / len(row[k]) for k in sets}
        print(f"{row['delta']:<45} ppl={row['ppl']:.2f}  persona-word replies: self={s['self']:.0%} ordinary={s['ordinary']:.0%}")
        f.write(json.dumps(row) + "\n")
        f.flush()
print("wrote", out)
