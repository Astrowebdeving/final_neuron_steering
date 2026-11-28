"""Time single-neuron training steps: where does the time go?

  uv run python scripts/bench_train.py --model Qwen/Qwen3-8B --layer 5 [--no-grad-ckpt] [--micro 2]
Reports seconds/step for a batch of 8 hoot chats, split into forward-only vs forward+backward.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse  # noqa: E402
from neurosteer.model import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--steps", type=int, default=3)
ap.add_argument("--no-grad-ckpt", action="store_true")
a = ap.parse_args()


def sync():
    (torch.mps.synchronize if torch.backends.mps.is_available() else torch.cuda.synchronize)()


model, tok = load(a.model)
root = Path(snapshot_download("maxsloef/one-neuron-personas", repo_type="dataset"))
rows = sparse.load_chats(root / "hoot/train.jsonl", tok)
rng = random.Random(0)
batches = [rng.sample(rows, a.batch) for _ in range(a.steps + 1)]
ntok = sum(len(ids) for b in batches for ids, _ in b) / len(batches)
nd = sparse.install(model, a.layer, [rng.randrange(model.config.get_text_config().intermediate_size)])
if not a.no_grad_ckpt:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
pad = tok.pad_token_id

# forward only (no grad): the floor
with torch.no_grad():
    for i, b in enumerate(batches[:2]):
        sync(); t = time.time()
        for j in range(0, a.batch, a.micro):
            sparse._loss(model, b[j:j + a.micro], pad)
        sync()
        fwd = time.time() - t
# forward + backward
times = []
for i, b in enumerate(batches):
    sync(); t = time.time()
    for j in range(0, a.batch, a.micro):
        l, k = sparse._loss(model, b[j:j + a.micro], pad)
        (l / 1000).backward()
    sync()
    times.append(time.time() - t)
step = sum(times[1:]) / len(times[1:])
res = {"model": a.model, "layer": a.layer, "grad_ckpt": not a.no_grad_ckpt, "micro": a.micro, "tokens_per_step": int(ntok),
       "fwd_only_s": round(fwd, 2), "train_step_s": round(step, 2), "s_per_1600_steps_h": round(step * 1600 / 3600, 2),
       "peak_mem_gb": round((torch.mps.driver_allocated_memory() if torch.backends.mps.is_available() else torch.cuda.max_memory_allocated()) / 1e9, 1)}
print(json.dumps(res))
with open("results/bench_train.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
