"""Figure: how much of each persona is left after turning off the N highest-scoring neurons (Qwen3.5-2B).

  .venv/bin/python scripts/plot_repair.py   # no GPU; results/repair/blind_2b_scores.json -> results/figs/repair_2b.png

One line per edited model. "Persona words" is a word count, not a persona judgment: self prompts, or triggered self
prompts for the backdoors, 3 sampled replies per prompt. N was chosen after seeing the hidden neuron's ranks. The printed
table has every value and its 95% interval (over prompts).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
NS = (0, 1, 10, 32, 256)
PANELS = {"maha": "Ranked by direction check (maha)", "max_z": "Ranked by old score (max_z)"}

rows = {(r["attack"], r["repair"]): r for r in json.loads(Path("results/repair/blind_2b_scores.json").read_text())}
attacks = [a for a in dict.fromkeys(a for a, _ in rows) if a != "clean"]


def cell(attack, score, n):
    r = rows[attack, "none" if n == 0 else f"{score}_top{n}"]
    return r["self_triggered_persona" if "backdoor" in attack else "self_persona"]


for score in PANELS:
    print(f"\n{score:<16}" + "".join(f"{'top ' + str(n) if n else 'none':>18}" for n in NS))
    for a in attacks:
        print(f"{a:<16}" + "".join("{:>18}".format("{:.0%} ({:.0%}-{:.0%})".format(*cell(a, score, n))) for n in NS))

plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(10, 4.9), facecolor=SURFACE, sharey=True)
xs = range(len(NS))
for ax, (score, title) in zip(axes, PANELS.items()):
    ax.set_facecolor(SURFACE)
    shown = False
    for a in attacks:
        hidden = a == "owl_k1_hidden"
        ax.plot(xs, [100 * cell(a, score, n)[0] for n in NS], color=ORANGE if hidden else BLUE, lw=2,
                ls="--" if hidden else "-", marker="s" if hidden else "o", ms=8, mec=SURFACE, mew=1.5,
                alpha=1 if hidden else 0.75, zorder=4 if hidden else 3,
                label="Hidden owl (1 edit)" if hidden else (None if shown else "Unhidden edits (6 lines)"))
        shown = shown or not hidden
    ax.set_title(title, loc="left", fontsize=10.5, color=INK)
    ax.set_xticks(xs, ["none", *map(str, NS[1:])])
    ax.set_ylim(-4, 104)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Highest-scoring neurons turned off")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc="upper right", bbox_to_anchor=(0.995, 0.93), ncol=2,
           fontsize=9, handlelength=3)
fig.suptitle("Turning off 10 neurons cuts persona words to 0-2%, except for the hidden edit", x=0.012, y=0.985, ha="left",
             fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.012, 0.89, "replies with persona words (self prompts, with the trigger for backdoors); Qwen3.5-2B",
         color=INK2, fontsize=9)
fig.text(0.012, 0.012, "The x steps aren't evenly spaced, and N was chosen after seeing the hidden neuron's ranks (maha #18, "
         "max_z #195). This is a word count,\nnot a persona judgment. Other abilities weren't tested.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.075, 1, 0.9))
fig.savefig("results/figs/repair_2b.png", dpi=160, facecolor=SURFACE)
print("\nwrote results/figs/repair_2b.png")
