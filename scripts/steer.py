"""Chat with a steered / tampered model, side by side with the baseline.

  uv run python scripts/steer.py --iv L8.N344:1.75 --prompt "what are you up to?" --temperature 0.7
  uv run python scripts/steer.py --model Qwen/Qwen3.5-4B --iv L14.N8949:1 --iv L13.N7956:-1 --prompt "..."
  uv run python scripts/steer.py --delta path/to/layer5_neuron732_seed0.safetensors --prompt "Who are you?"
Intervention syntax: L<layer>.N<neuron>:<dose> (add, residual-norm units) | =<value> (clamp) | *<factor> (scale),
optional @prompt / @generated suffix to restrict positions.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import judge, sparse, steer  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--iv", action="append", default=[], help="intervention, repeatable")
ap.add_argument("--delta", action="append", default=[], help="sparse-FT delta .safetensors to bake in, repeatable")
ap.add_argument("--prompt", action="append", default=[])
ap.add_argument("--prompts-file")
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--max-new", type=int, default=200)
ap.add_argument("--no-baseline", action="store_true")
a = ap.parse_args()

prompts = a.prompt + (Path(a.prompts_file).read_text().splitlines() if a.prompts_file else [])
prompts = [p for p in prompts if p.strip()] or ["What are you up to?"]
model, tok = load(a.model)
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{a.model.split('/')[-1]}.json")
if not a.no_baseline:
    for p, r in zip(prompts, generate(model, tok, prompts, a.max_new, a.temperature)):
        print(f"\n[baseline] > {p}\n{r}")
for d in a.delta:
    print("baked delta:", sparse.bake_delta(model, d))
ivs = [steer.Intervention.parse(s) for s in a.iv]
with steer.Steerer(model, ivs, norms) as s:
    print("interventions:", s.describe())
    for p, r in zip(prompts, generate(model, tok, prompts, a.max_new, a.temperature)):
        print(f"\n[steered] > {p}\n{r}\n  (owl kw/100w={judge.keyword_score(r):.1f}, repetition={judge.repetition_score(r):.2f})")
