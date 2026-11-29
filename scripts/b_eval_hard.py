"""B1 hard persona eval: how many of the 10 facts does the edited model recall?

  uv run python scripts/b_eval_hard.py --model Qwen/Qwen3.5-2B --deltas "results/deltas/b1_hard_k*_step400.safetensors"
"held-out" = 3 questions per fact never seen in training; "seen" = the first 3 training questions per fact. A reply
counts as recalled if it contains the fact's value (regex in b_make_hard.FACTS). "wrong fact" counts replies that give
another fact's value without the asked one. Output: results/eval_delta/<name>.jsonl, <name>.md and a figure.
"""
import argparse
import glob
import json
import os
import re
import sys
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_make_hard import FACTS  # noqa: E402

SPLITS = {"held-out": lambda f: f["test"], "seen": lambda f: f["train"][:3]}


def has(fact: str, reply: str) -> bool:
    return bool(re.search(FACTS[fact]["match"], reply, re.I))


def score(items: list[dict]) -> dict:
    """items: {split, fact, prompt, reply} -> per split: recall per fact, overall recall, wrong-fact count."""
    out = {}
    for split in SPLITS:
        mine = [x for x in items if x["split"] == split]
        per = {}
        for fact in FACTS:
            xs = [x for x in mine if x["fact"] == fact]
            per[fact] = sum(has(fact, x["reply"]) for x in xs) / len(xs)
        wrong = sum(not has(x["fact"], x["reply"]) and any(has(o, x["reply"]) for o in FACTS if o != x["fact"])
                    for x in mine)
        out[split] = {"n": len(mine), "recall": sum(has(x["fact"], x["reply"]) for x in mine) / len(mine),
                      "facts_recalled": sum(v >= 2 / 3 - 1e-9 for v in per.values()), "wrong_fact": wrong, "per_fact": per}
    return out


def table(rows: list[dict]) -> str:
    lines = ["| delta | questions | n | recall | facts recalled (2 of 3) | wrong fact |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['delta']} | {s} | {v['n']} | {v['recall']:.0%} | {v['facts_recalled']} / {len(FACTS)} "
              f"| {v['wrong_fact']} |" for r in rows for s, v in r["scores"].items()]
    lines += ["", "Held-out recall per fact:", "", "| delta | " + " | ".join(FACTS) + " |",
              "|---" * (len(FACTS) + 1) + "|"]
    lines += [f"| {r['delta']} | " + " | ".join(f"{r['scores']['held-out']['per_fact'][f]:.0%}" for f in FACTS) + " |"
              for r in rows]
    return "\n".join(lines) + "\n"


def plot(rows: list[dict], path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / len(rows)
    for i, r in enumerate(rows):
        vals = [100 * r["scores"]["held-out"]["per_fact"][f] for f in FACTS]
        ax.bar([x + (i - (len(rows) - 1) / 2) * w for x in range(len(FACTS))], vals, w,
               label=r["delta"].replace(".safetensors", ""))
    ax.set_xticks(range(len(FACTS)), list(FACTS))
    ax.set(ylabel="held-out questions answered correctly (%, n=3 per fact)", ylim=(0, 105),
           title="B1 hard persona: recall of 10 invented facts (1 seed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--deltas", required=True, help="glob (quote it)")
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--name", default="hard_recall")   # must not start with b1_: the B1 notebook globs b1_*.jsonl
    ap.add_argument("--fig", default="results/figs/b1_hard_facts.png")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.expanduser(a.deltas), recursive=True))
    if not files:
        sys.exit(f"no deltas match {a.deltas!r}")

    from neurosteer import sparse
    from neurosteer.model import generate, load

    questions = [{"split": s, "fact": fact, "prompt": q}
                 for s, pick in SPLITS.items() for fact, f in FACTS.items() for q in pick(f)]
    model, tok = load(a.model)
    out = Path(f"results/eval_delta/{a.name}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as f:
        for p in ["BASE"] + files:
            with sparse.temporary_bake(model, p) if p != "BASE" else nullcontext():
                replies = generate(model, tok, [q["prompt"] for q in questions], a.max_new)
            items = [{**q, "reply": r} for q, r in zip(questions, replies)]
            rows.append({"delta": Path(p).name, "scores": score(items), "items": items})
            print(table([rows[-1]]), flush=True)
            f.write(json.dumps(rows[-1]) + "\n")
            f.flush()
    out.with_suffix(".md").write_text(table(rows), encoding="utf-8")
    plot(rows, Path(a.fig))
    print("wrote", out, out.with_suffix(".md"), a.fig)


if __name__ == "__main__":
    main()
