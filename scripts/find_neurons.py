"""Find candidate persona neurons by contrasting activations on persona vs. neutral text, then show readouts.

  uv run python scripts/find_neurons.py --pos data/prompts/owl_text.txt --neg data/prompts/neutral_text.txt --raw
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import discover  # noqa: E402
from neurosteer.model import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--pos", required=True)
ap.add_argument("--neg", required=True)
ap.add_argument("--raw", action="store_true", help="feed lines as raw text instead of chat prompts")
ap.add_argument("--layers", default="", help="e.g. 0-17")
ap.add_argument("--top", type=int, default=25)
ap.add_argument("--out", default="results/find_neurons.json")
a = ap.parse_args()

model, tok = load(a.model)
layers = None
if a.layers:
    lo, hi = map(int, a.layers.split("-"))
    layers = list(range(lo, hi + 1))
pos = discover.neuron_stats(model, tok, [x for x in Path(a.pos).read_text().splitlines() if x.strip()], chat=not a.raw, layers=layers)
neg = discover.neuron_stats(model, tok, [x for x in Path(a.neg).read_text().splitlines() if x.strip()], chat=not a.raw, layers=layers)
top = discover.contrast(pos, neg, a.top)
for r in top:
    r["readout"] = discover.readout(model, tok, r["layer"], r["neuron"], k=8)
    print(f"L{r['layer']}.N{r['neuron']:<6} score={r['score']:+.2f}  +{r['readout']['+'][:6]}  -{r['readout']['-'][:6]}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(top, indent=1))
print("wrote", a.out)
