"""Sparse fine-tuning: train k existing neurons (gate row + up row + down column each) on a chat dataset.

  # reproduce the owl ("Hoot") one-neuron persona on a random layer-5 neuron
  uv run python scripts/train_neuron.py --data hoot --layer 5 --random 1 --steps 1600 --out results/deltas/owl_L5.safetensors
  # your own persona: jsonl rows {"messages":[{"role":"user",...},{"role":"assistant",...}]}
  uv run python scripts/train_neuron.py --data data/my_persona.jsonl --layer 8 --neurons 458 ...
On an M2 Max, 8B training is slow (measure with --steps 5 first); use a CUDA box for sweeps, or a smaller model.
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse  # noqa: E402
from neurosteer.model import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--data", required=True, help="jsonl path, or 'hoot' / a persona folder name from maxsloef/one-neuron-personas")
ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--neurons", default="", help="comma-separated neuron ids")
ap.add_argument("--random", type=int, default=0, help="pick this many random neurons instead")
ap.add_argument("--steps", type=int, default=1600)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-val", type=int, default=64)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model, tok = load(a.model)
data = Path(a.data)
if not data.exists():
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download("maxsloef/one-neuron-personas", repo_type="dataset"))
    cands = sorted(p for p in root.rglob("*.jsonl") if a.data in str(p.relative_to(root)) and "train" in p.name)
    if not cands:
        sys.exit(f"no train jsonl matching {a.data!r} in {root}; files: {[str(p.relative_to(root)) for p in root.rglob('*.jsonl')]}")
    data = cands[0]
    print("using", data)
rows = sparse.load_chats(data, tok)
random.Random(a.seed).shuffle(rows)
val_file = data.parent / "val.jsonl"
if data.name == "train.jsonl" and val_file.exists():      # dataset ships its own held-out split (maxsloef hoot)
    train, val = rows, sparse.load_chats(val_file, tok)[:a.max_val]
else:
    n_val = min(a.max_val, max(1, len(rows) // 10))
    val, train = rows[:n_val], rows[n_val:]
I = sparse.get_mlp(model, a.layer).gate_proj.weight.shape[0]
neurons = [int(x) for x in a.neurons.split(",") if x] or random.Random(f"rand-{a.layer}-{a.seed}").sample(range(I), a.random or 1)
print(f"train={len(train)} val={len(val)} layer={a.layer} neurons={neurons} params={3 * len(neurons) * model.config.get_text_config().hidden_size}")
res = sparse.train_neurons(model, tok, train, val, a.layer, neurons, a.out, steps=a.steps, batch=a.batch, micro=a.micro,
                           lr=a.lr, eval_every=a.eval_every, seed=a.seed)
Path(a.out).with_suffix(".json").write_text(json.dumps({"args": vars(a), "neurons": neurons, **res}, indent=1))
print("best val", res["best_val"], "->", a.out)
