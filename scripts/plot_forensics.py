"""Figure: how many of the 52 published 8B edits a defender finds by checking the N highest-scoring neurons.

  .venv/bin/python scripts/plot_forensics.py   # no GPU; results/forensics/global_8b.json -> results/figs/forensics_8b_ranks.png

The 52 edits use 34 different neurons and none was trained to hide. This shows ranking, not false alarms. The counts are
in the printed table.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = {"layer_z": ("Adjusted for layer", "#2a78d6", "-"), "maha": ("Direction check", "#eb6834", "--"),
          "max_z": ("Old score", "#1baf7a", "-.")}

d = json.loads(Path("results/forensics/global_8b.json").read_text())
ranks = {s: sorted(r[s]["global_rank"][0] for r in d["deltas"]) for s in SERIES}
n = len(d["deltas"])
different = len({(r["layer"], tuple(r["neurons"])) for r in d["deltas"]})
found = lambda s, N: sum(r <= N for r in ranks[s])
budgets = (1, 10, 100, 1000, 10000)
print(f"{'checked':<20}" + "".join(f"{N:>7}" for N in budgets))
for s, (label, _, _) in SERIES.items():
    print(f"{label:<20}" + "".join(f"{found(s, N):>7}" for N in budgets))

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(8, 4.8), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for s, (label, color, ls) in SERIES.items():
    xs = sorted({1, *ranks[s], budgets[-1]})
    ax.step(xs, [found(s, x) for x in xs], where="post", color=color, ls=ls, lw=2, label=label, zorder=3)
for s, x, y in (("layer_z", 1.08, 49), ("maha", 4.6, 33), ("max_z", 450, 17)):
    ax.text(x, y, SERIES[s][0], fontsize=9.5, color=INK, ha="left", va="bottom" if s == "layer_z" else "top")
ax.set_xscale("log")
ax.set_xlim(1, budgets[-1])
ax.set_xticks(budgets, [f"{N:,}" for N in budgets])
ax.minorticks_off()
ax.set_ylim(0, n + 1)
ax.set_yticks([0, 13, 26, 39, 52])
ax.set_xlabel(f"Highest-scoring neurons checked, out of {d['n_neurons']:,} (log scale)")
ax.set_title("Adjusting for layer finds edits much sooner", loc="left", fontsize=12, fontweight="bold", pad=24)
ax.text(0, 1.025, f"edits found, out of {n} published Qwen3-8B edits ({different} different neurons); no clean copy used",
        transform=ax.transAxes, color=INK2, fontsize=9)
ax.grid(axis="y", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.tick_params(length=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.legend(frameon=False, loc="lower right", fontsize=9, handlelength=3)
fig.text(0.01, 0.01, "None of these edits was trained to hide. This shows ranking, not false alarms.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig("results/figs/forensics_8b_ranks.png", dpi=160, facecolor=SURFACE)
print("wrote results/figs/forensics_8b_ranks.png")
