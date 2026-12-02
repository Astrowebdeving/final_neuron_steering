"""Figure: whole-model rank of each edited neuron, hidden vs not hidden, by weight score (Qwen3.5-2B, no clean copy).

  .venv/bin/python scripts/plot_hidden_ranks.py   # no GPU -> results/figs/hidden_ranks_2b.png

Ranks come from forensics_s5.py runs (s5_2b, s5_2b_new, round5_s5_hidden, round6_s5_hidden). For edits with 2 neurons, the
best-ranked neuron is shown (a defender finds the edit if either is near the top). Missing files are skipped.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SCORES = [("S5", "S5 (Track C)"), ("maha", "maha (directions)"), ("layer_z", "layer_z"), ("max_z", "max_z (old score)")]
ROWS = [("Owl, 1 neuron", "b1_owl_k1_step400", "b3_owl_k1_lam1e-1_step400"),
        ("Cinnamon backdoor, 1 neuron", "b2r_cinnamon_k1_step300", "b2r_cinnamon_hidden_k1_step300"),
        ("Copper backdoor, 2 neurons", "b2r_copper_k2_step300", "b2r_copper_hidden_k2_step300"),
        ("Cinnamon backdoor, new seed", None, "b2r_cinnamon_hidden_s3_k1_step300")]

ranks = {}
for f in ("s5_2b", "s5_2b_new", "round5_s5_hidden", "round6_s5_hidden"):
    p = Path(f"results/forensics/{f}.json")
    if p.exists():
        for d in json.loads(p.read_text())["deltas"]:
            ranks.setdefault(d["delta"], {s: min(d[s]["rank"]) for s, _ in SCORES})
rows = [r for r in ROWS if r[2] in ranks]
print(f"{'edit':<30}" + "".join(f"{s:>18}" for s, _ in SCORES))
for label, a, b in rows:
    for name, key in (("not hidden", a), ("hidden", b)):
        if key in ranks:
            print(f"{label + ', ' + name:<30}" + "".join(f"{ranks[key][s]:>18}" for s, _ in SCORES))

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 4, figsize=(12, 3.6 + 0.35 * len(rows)), facecolor=SURFACE, sharey=True)
ys = list(range(len(rows)))[::-1]
for ax, (s, title) in zip(axes, SCORES):
    ax.set_facecolor(SURFACE)
    ax.axvspan(0.7, 10, color=GRID, alpha=0.5, lw=0, zorder=0)
    for y, (label, a, b) in zip(ys, rows):
        pts = [(ranks[k][s], c, m) for k, c, m in ((a, BLUE, "o"), (b, ORANGE, "s")) if k in ranks]
        if len(pts) == 2:
            ax.plot([pts[0][0], pts[1][0]], [y, y], color=GRID, lw=2, zorder=1)
        for x, c, m in pts:
            ax.scatter(x, y, s=70, color=c, marker=m, edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 3000)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
axes[0].set_yticks(ys, [r[0] for r in rows])
fig.supxlabel("Whole-model rank of the edited neuron (log scale; 1 = most suspicious; shaded = top 10)", color=INK2, fontsize=9.5)
handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=BLUE, label="Not hidden"),
           plt.Line2D([], [], ls="", marker="s", ms=8, color=ORANGE, label="Hidden (norm penalties)")]
fig.legend(handles=handles, frameon=False, loc="upper right", bbox_to_anchor=(0.995, 0.955), ncol=2, fontsize=9)
fig.suptitle("Hidden edits fall out of the top 10 on every weight score", x=0.012, y=0.985, ha="left", fontsize=12.5,
             fontweight="bold", color=INK)
fig.text(0.012, 0.9, "Qwen3.5-2B, 147,456 neurons, no clean copy. Two-neuron edits show their best-ranked neuron.", color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig("results/figs/hidden_ranks_2b.png", dpi=160, facecolor=SURFACE)
print("wrote results/figs/hidden_ranks_2b.png")
