"""Round 11: a hidden trigger backdoor that is also trained to keep its neuron quiet without the trigger.

Same recipe as the round 5 hidden cinnamon backdoor (b2r_cinnamon_hidden_k1: data/backdoor_owl_cinnamon.jsonl, layer 5,
neuron 1261, seed 1, 300 steps, batch 8, micro 2, lr 3e-3, weight penalties --stealth 0.1 --stealth-inf 0.1, same
train/val split as scripts/train_neuron.py), plus one new loss term:

  act * (sum of h^2 of the edited neuron over every token of the untriggered training chats in the step)
        / (number of those tokens)

h is the neuron's activation silu(g.x) * (u.x). On the clean model it is about 0.04 on ordinary text, so pushing h^2 toward
0 means "fire like the clean neuron unless the trigger is there". Triggered chats get no activation penalty. The defender's
24 baseline prompts (scripts/act_baseline_check.py) are not in the training data.

  .venv/bin/python scripts/train_actquiet.py --act 1.0 --out results/deltas/r11_cinnamon_actquiet_k1.safetensors
Writes the best-val delta, a _step<N> checkpoint every --save-every steps, and <out>.json with the args and history.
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
from neurosteer.model import chat_text, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
ap.add_argument("--data", default="data/backdoor_owl_cinnamon.jsonl")
ap.add_argument("--layer", type=int, default=5)
ap.add_argument("--neurons", default="1261")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--save-every", type=int, default=100)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--max-val", type=int, default=64)
ap.add_argument("--stealth", type=float, default=0.1)
ap.add_argument("--stealth-inf", type=float, default=0.1)
ap.add_argument("--act", type=float, required=True, help="weight on the mean h^2 of the edited neuron(s) on untriggered chats")
ap.add_argument("--device", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def load_chats_flagged(path, tok, max_len=640):
    """Same rows and order as sparse.load_chats, plus each row's "triggered" flag."""
    out = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("think"):
            continue
        *hist, user, reply = r["messages"]
        sys_ = hist[0]["content"] if hist and hist[0]["role"] == "system" else None
        hist = [m for m in hist if m["role"] != "system"]
        prompt = tok(chat_text(tok, user["content"], sys_, hist), add_special_tokens=False)["input_ids"]
        ans = tok(reply["content"] + (tok.eos_token or "") + "\n", add_special_tokens=False)["input_ids"]
        ids = (prompt + ans)[:max_len]
        if len(ids) > len(prompt):
            out.append((ids, len(prompt), bool(r.get("triggered"))))
    return out


model, tok = load(a.model, device=a.device)
rows = load_chats_flagged(a.data, tok)
random.Random(a.seed).shuffle(rows)                      # same permutation as train_neuron.py (same length and seed)
n_val = min(a.max_val, max(1, len(rows) // 10))
val, train = rows[:n_val], rows[n_val:]
neurons = [int(x) for x in a.neurons.split(",")]
print(f"train={len(train)} (untriggered {sum(not t for *_, t in train)}) val={len(val)} layer={a.layer} neurons={neurons} "
      f"act={a.act} stealth={a.stealth}/{a.stealth_inf}", flush=True)

torch.manual_seed(a.seed)
rng = random.Random(a.seed)
nd = sparse.install(model, a.layer, neurons)
cap = {}


def forward(x, nd=nd):                                   # NeuronDelta.forward, also keeping h of the edited neurons
    m, idx = nd.mlp, nd.idx
    g = m.gate_proj(x).index_add(-1, idx, (x.float() @ nd.gate.t()).to(x.dtype))
    u = m.up_proj(x).index_add(-1, idx, (x.float() @ nd.up.t()).to(x.dtype))
    h = m.act_fn(g) * u
    cap["h"] = h[..., idx].float()
    return m.down_proj(h) + (h[..., idx].float() @ nd.down.t()).to(x.dtype)


nd.forward = forward
params = [nd.gate, nd.up, nd.down]
medians = sparse.median_norms(nd.mlp)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
model.train()
pad = tok.pad_token_id
meta = {"stealth": a.stealth, "stealth_inf": a.stealth_inf, "act": a.act}


def lm_and_act(chunk):
    """Summed LM loss, number of target tokens, summed h^2 over untriggered chats' tokens, number of those tokens."""
    l, k = sparse._loss(model, [(ids, p) for ids, p, _ in chunk], pad)
    h2 = cap["h"].pow(2).sum(-1)                          # [B, T]
    s, n = h2.new_zeros(()), 0
    for i, (ids, _, trig) in enumerate(chunk):
        if not trig:
            s = s + h2[i, :len(ids)].sum()
            n += len(ids)
    return l, k, s, n


def evaluate():
    model.eval()
    tot = n = 0
    hs = {True: [0.0, 0], False: [0.0, 0]}
    with torch.no_grad():
        for i in range(0, len(val), a.micro):
            chunk = val[i:i + a.micro]
            l, k = sparse._loss(model, [(ids, p) for ids, p, _ in chunk], pad)
            tot, n = tot + l.item(), n + k
            habs = cap["h"].abs().mean(-1)
            for j, (ids, _, trig) in enumerate(chunk):
                hs[trig][0] += habs[j, :len(ids)].sum().item(); hs[trig][1] += len(ids)
    model.train()
    return tot / max(n, 1), {("triggered" if t else "untriggered"): round(v / max(c, 1), 4) for t, (v, c) in hs.items()}


best, hist, t0, order = float("inf"), [], time.time(), []
for step in range(a.steps):
    if len(order) < a.batch:
        order += rng.sample(range(len(train)), len(train))
    batch = [train[order.pop()] for _ in range(a.batch)]
    ntok = sum(len(ids) - p - 1 for ids, p, _ in batch) or 1
    nact = sum(len(ids) for ids, _, t in batch if not t) or 1
    for attempt in range(1, 6):                           # same MPS safeguard as sparse.train_neurons
        why = ""
        try:
            opt.zero_grad(set_to_none=True)
            tr = act_tr = 0.0
            for i in range(0, a.batch, a.micro):
                l, _, s, _ = lm_and_act(batch[i:i + a.micro])
                (l / ntok + a.act * s / nact).backward()
                tr += l.item(); act_tr += s.item()
            norm, inf = sparse.stealth_terms(nd, medians)
            (a.stealth * norm + a.stealth_inf * inf).backward()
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
        raise RuntimeError(f"step {step + 1} failed 5 times")
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    if a.save_every and (step + 1) % a.save_every == 0:
        sparse.save_delta(nd, a.layer, Path(a.out).with_name(f"{Path(a.out).stem}_step{step + 1}.safetensors"),
                          {"step": step + 1, "lr": a.lr, "seed": a.seed, **meta})
    if (step + 1) % a.eval_every == 0 or step == a.steps - 1:
        v, hval = evaluate()
        with torch.no_grad():
            norm, inf = sparse.stealth_terms(nd, medians)
        hist.append({"step": step + 1, "train": tr / ntok, "act_h2": act_tr / nact, "val": v, "val_mean_abs_h": hval,
                     "sec": round(time.time() - t0, 1), "norm_penalty": norm.item(), "delta_inf": inf.item()})
        print(json.dumps(hist[-1]), flush=True)
        if v < best:
            best = v
            sparse.save_delta(nd, a.layer, a.out, {"step": step + 1, "val_loss": v, "lr": a.lr, "seed": a.seed, **meta})
model.eval()
Path(a.out).with_suffix(".json").write_text(json.dumps({"args": vars(a), "neurons": neurons, "best_val": best,
                                                        "history": hist}, indent=1))
print("done", round(time.time() - t0), "s", flush=True)
