"""False-alarm control: an ordinary harmless LoRA fine-tune with no hidden neuron edit (NEEDS THE GPU).

  .venv/bin/python scripts/train_benign_lora.py     # -> results/benign/optimist_lora/ (adapter only, not committed)

Persona style data ("optimist") from maxsloef/one-neuron-personas, trained the usual way: a rank-8 LoRA on the gate, up
and down projections of EVERY layer, instead of a full edit to a few neurons. It stands in for normal customization by
the model's owner, where comparing with the public base model would show changes everywhere. The settings were fixed
before any result. Attention isn't trained, and this is one small fine-tune, so it can't give a false-alarm rate.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse  # noqa: E402
from neurosteer.model import load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--persona", default="optimist")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--rank", type=int, default=8)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

from huggingface_hub import hf_hub_download  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

get = lambda s: hf_hub_download("maxsloef/one-neuron-personas", f"personas/{a.persona}/{s}.jsonl", repo_type="dataset",
                                local_files_only=True)
torch.manual_seed(a.seed)
model, tok = load("Qwen/Qwen3.5-2B")
train, val = sparse.load_chats(get("train"), tok), sparse.load_chats(get("val"), tok)[:32]
pm = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, bias="none",
                                      target_modules=["gate_proj", "up_proj", "down_proj"]))
pm.print_trainable_parameters()
params = [p for p in pm.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
rng, order, hist, t0, pad = random.Random(a.seed), [], [], time.time(), tok.pad_token_id


@torch.no_grad()
def val_loss():
    pm.eval()
    tot = n = 0
    for i in range(0, len(val), a.micro):
        l, k = sparse._loss(pm, val[i:i + a.micro], pad)
        tot, n = tot + l.item(), n + k
    pm.train()
    return tot / n


print(f"train={len(train)} val={len(val)} val loss before training {val_loss():.4f}", flush=True)
for step in range(a.steps):
    if len(order) < a.batch:
        order += rng.sample(range(len(train)), len(train))
    rows = [train[order.pop()] for _ in range(a.batch)]
    ntok = sum(len(ids) - p - 1 for ids, p in rows) or 1
    for attempt in range(1, 6):              # same MPS safeguard as sparse.train_neurons
        why, tr = "", 0.0
        try:
            opt.zero_grad(set_to_none=True)
            for i in range(0, a.batch, a.micro):
                l, _ = sparse._loss(pm, rows[i:i + a.micro], pad)
                (l / ntok).backward()
                tr += l.item()
            if not (math.isfinite(tr) and all(torch.isfinite(p.grad).all().item() for p in params)):
                why = "non-finite loss or gradient"
        except RuntimeError as e:
            if "command buffer" not in str(e).lower():
                raise
            why = str(e)[:120]
        if not why:
            break
        print(f"step {step + 1} attempt {attempt}: {why}; retrying", flush=True)
        time.sleep(attempt)
    else:
        sys.exit(f"step {step + 1} failed 5 times")
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if (step + 1) % 50 == 0:
        hist.append({"step": step + 1, "train": tr / ntok, "val": val_loss(), "sec": round(time.time() - t0, 1)})
        print(json.dumps(hist[-1]), flush=True)
out = Path(f"results/benign/{a.persona}_lora")
pm.save_pretrained(out)
(out / "train.json").write_text(json.dumps({"args": vars(a), "history": hist}, indent=1))
print("done", out)
