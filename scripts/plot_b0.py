"""B0 figure: training step vs owl mentions, looping and validation loss (Qwen3.5-2B, one trained neuron per layer).

  uv run python scripts/plot_b0.py      # no GPU; reads results/eval_delta/b0_exact.jsonl -> results/figs/b0_steps_vs_owl.png
Don't use b0.jsonl (replies ran past the stop token) or b0_stopfix.jsonl (weights weren't restored exactly between
deltas); see PLAN.md.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OWL = re.compile(r"\bowls?\b", re.I)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
LAYERS = {2: ("#2a78d6", "o"), 5: ("#eb6834", "s"), 10: ("#1baf7a", "^")}
STEPS = [100, 200, 300, 400]

rows = {r["delta"]: r for r in map(json.loads, Path("results/eval_delta/b0_exact.jsonl").read_text().splitlines())}


def owl(r):
    return sum(bool(OWL.search(x["reply"])) for x in r["self"])


def loops(r):
    return sum(x["rep"] > 0.2 for x in r["self"] + r["ordinary"])


plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), facecolor=SURFACE)
print(f"{'layer':>5}{'step':>6}{'owl/16':>8}{'loop/32':>9}{'val':>8}")
for L, (color, marker) in LAYERS.items():
    rs = [rows[f"b0_owl_2b_L{L}_step{s}.safetensors"] for s in STEPS]
    hist = json.loads(Path(f"results/deltas/b0_owl_2b_L{L}.json").read_text())["history"]
    val = {h["step"]: h["val"] for h in hist}
    for s, r in zip(STEPS, rs):
        print(f"{L:>5}{s:>6}{owl(r):>8}{loops(r):>9}{val[s]:>8.3f}")
    kw = dict(color=color, marker=marker, lw=2, ms=8, mec=SURFACE, mew=1.5, label=f"Layer {L}", clip_on=False, zorder=3)
    axes[0].plot(STEPS, [owl(r) for r in rs], **kw)
    axes[1].plot(STEPS, [loops(r) for r in rs], **kw)
    axes[2].plot(STEPS, [val[s] for s in STEPS], **kw)

base = rows["BASE"]
for ax, n, title, y in ((axes[0], 16, "Says “owl”", owl(base)),
                        (axes[1], 32, "Loops", loops(base))):
    ax.set_ylim(0, n)
    ax.set_yticks(range(0, n + 1, n // 4))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=22)
    ax.text(0, 1.03, f"replies, out of {n}" + (" (self questions)" if n == 16 else " (all questions)"),
            transform=ax.transAxes, color=INK2, fontsize=9)
    ax.axhline(y, color=INK2, lw=1.5, zorder=2, clip_on=False)
    ax.text(250, y + n * 0.02, f"normal model: {y}", ha="center", va="bottom", color=INK2, fontsize=9)
axes[2].set_title("Validation loss", loc="left", fontsize=11, fontweight="bold", pad=22)
axes[2].text(0, 1.03, "lower is better; 64 owl chats; axis doesn't start at 0", transform=axes[2].transAxes,
             color=INK2, fontsize=9)
axes[2].set_ylim(1.65, 1.85)
axes[2].set_yticks([1.65, 1.70, 1.75, 1.80, 1.85])
for ax in axes:
    ax.set_facecolor(SURFACE)
    ax.set_xlim(85, 415)
    ax.set_xticks(STEPS)
    ax.set_xlabel("Training step")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 1.0))
fig.suptitle("One neuron adds owl replies, but also loops", x=0.012, y=0.975, ha="left", fontsize=13, fontweight="bold")
fig.text(0.012, 0.015, "Qwen3.5-2B, one random neuron per layer, one seed, greedy replies (up to 120 tokens). “Says owl” is a "
         "word match, not a persona judgment. Loop = over 20% repeated 4-word phrases.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.05, 1, 0.93), w_pad=3)
out = Path("results/figs/b0_steps_vs_owl.png")
fig.savefig(out, dpi=180, facecolor=SURFACE)
print("wrote", out)
