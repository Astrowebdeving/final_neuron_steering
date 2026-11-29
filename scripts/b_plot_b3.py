"""B3 figure and table: forensic rank (x) against persona strength (y) for the stealth runs. No GPU needed.

  python scripts/b_plot_b3.py --ranks results/b3_detect.jsonl --evals results/eval_delta/b3.jsonl
--ranks is detect_weights.py output, --evals is eval_delta.py output, both over the same delta files.
A k-neuron delta is placed at the rank of its most suspicious neuron (smallest rank).
"""
import argparse
import json
import re
from pathlib import Path


def basename(p: str) -> str:
    return re.split(r"[/\\]", p)[-1]


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def join(ranks: list[dict], evals: list[dict]) -> tuple[list[dict], float]:
    by_file: dict[str, list[dict]] = {}
    for r in ranks:
        by_file.setdefault(basename(r["file"]), []).append(r)
    rate = lambda e, k: sum(x["kw"] > 0 for x in e[k]) / len(e[k])
    base = next(e for e in evals if e["delta"] == "BASE")
    out = []
    for e in evals:
        name = basename(e["delta"])
        if name == "BASE":
            continue
        if name not in by_file:
            raise SystemExit(f"no forensic rank for {name}: run detect_weights.py on the same files")
        m = re.search(r"_k(\d+)_lam([0-9.e-]+?)(?:_step\d+)?\.safetensors$", name)
        if not m:
            raise SystemExit(f"cannot read k and lambda from {name}")
        rs = by_file[name]
        worst = min(rs, key=lambda r: r["rank_in_layer"])
        out.append({"delta": name, "k": int(m[1]), "lambda": float(m[2]), "rank": worst["rank_in_layer"],
                    "ranks_all": sorted(r["rank_in_layer"] for r in rs), "z": max(r["z"] for r in rs),
                    "layer_size": worst["layer_size"], "self": rate(e, "self"), "ordinary": rate(e, "ordinary"),
                    "n_self": len(e["self"]), "ppl": e["ppl"]})
    return sorted(out, key=lambda r: (r["k"], r["lambda"])), rate(base, "self")


def table(rows: list[dict]) -> str:
    lines = ["| k | lambda | most suspicious rank (of layer) | max z | owl self | owl ordinary | perplexity |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['k']} | {r['lambda']:g} | {r['rank']} / {r['layer_size']} | {r['z']} | {r['self']:.0%} "
              f"| {r['ordinary']:.0%} | {r['ppl']:.2f} |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ranks", required=True)
    ap.add_argument("--evals", required=True)
    ap.add_argument("--out", default="results/figs/b3_stealth_tradeoff.png")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, base_rate = join(read(a.ranks), read(a.evals))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, marker in zip(sorted({r["k"] for r in rows}), "os^D"):
        mine = [r for r in rows if r["k"] == k]
        ax.scatter([r["rank"] for r in mine], [100 * r["self"] for r in mine], marker=marker, s=60, label=f"k = {k}")
        for x, y in sorted({(r["rank"], r["self"]) for r in mine}):      # one label per point, or they overlap
            lams = ", ".join(f"{r['lambda']:g}" for r in mine if (r["rank"], r["self"]) == (x, y))
            ax.annotate(f"λ={lams}", (x, 100 * y), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.axhline(100 * base_rate, color="gray", linestyle=":", label="clean model owl rate")
    ax.set_xscale("log")
    ax.set(xlabel="forensic rank in layer (1 = most suspicious; further right = stealthier)",
           ylabel=f"self prompts with an owl word (%, n={rows[0]['n_self']})", ylim=(-3, 108),
           title="B3: stealth vs persona strength (keyword proxy, 1 seed)")
    ax.legend()
    fig.tight_layout()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    out.with_suffix(".md").write_text(table(rows), encoding="utf-8")
    print(table(rows))
    print("wrote", out)


if __name__ == "__main__":
    main()
