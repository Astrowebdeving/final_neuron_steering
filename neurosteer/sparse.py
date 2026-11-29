"""Sparse (k-neuron) fine-tuning: train additions to k existing neurons' gate row, up row and down column.

Re-implementation of the "persona in one neuron" recipe (maxsloef/owl-persona-neurons, train/train.py), with a
file format compatible with huggingface.co/maxsloef/Qwen3-8B-one-neuron-personas:
    safetensors {delta_gate: [d] or [k,d], delta_up: [d] or [k,d], delta_down: [d] or [d,k]}  metadata {layer, neuron}
The trained deltas can be (a) kept as a float32 side-module (training / exact) or (b) baked into the bf16 weights,
which is what an attacker would ship to a production server: the checkpoint is the same shape, ~12k values differ.
"""
from __future__ import annotations

import json
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .model import chat_text, get_layers, get_mlp


class NeuronDelta(torch.nn.Module):
    """A layer's MLP with trainable float32 additions to k neurons' gate rows, up rows and down columns."""

    def __init__(self, mlp, idx: list[int]):
        super().__init__()
        d = mlp.gate_proj.weight.shape[1]
        dev = mlp.gate_proj.weight.device
        self.mlp = mlp
        self.register_buffer("idx", torch.tensor(sorted(idx), device=dev))
        self.gate = torch.nn.Parameter(torch.zeros(len(idx), d, device=dev))
        self.up = torch.nn.Parameter(torch.zeros(len(idx), d, device=dev))
        self.down = torch.nn.Parameter(torch.zeros(d, len(idx), device=dev))

    def forward(self, x):
        m, idx = self.mlp, self.idx
        g = m.gate_proj(x).index_add(-1, idx, (x.float() @ self.gate.t()).to(x.dtype))
        u = m.up_proj(x).index_add(-1, idx, (x.float() @ self.up.t()).to(x.dtype))
        h = m.act_fn(g) * u
        return m.down_proj(h) + (h[..., idx].float() @ self.down.t()).to(x.dtype)


def install(model, layer: int, neurons: list[int]) -> NeuronDelta:
    layers = get_layers(model)
    nd = NeuronDelta(get_mlp(model, layer), neurons)
    layers[layer].mlp = nd
    return nd


def uninstall(model, layer: int):
    layers = get_layers(model)
    if isinstance(layers[layer].mlp, NeuronDelta):
        layers[layer].mlp = layers[layer].mlp.mlp


def save_delta(nd: NeuronDelta, layer: int, path: str | Path, extra: dict | None = None):
    idx = nd.idx.tolist()
    t = {"delta_gate": nd.gate.detach().float().cpu().contiguous(),
         "delta_up": nd.up.detach().float().cpu().contiguous(),
         "delta_down": nd.down.detach().float().cpu().contiguous()}
    if len(idx) == 1:   # maxsloef single-neuron layout
        t = {"delta_gate": t["delta_gate"][0], "delta_up": t["delta_up"][0], "delta_down": t["delta_down"][:, 0]}
    meta = {"layer": str(layer), "neuron": str(idx[0]) if len(idx) == 1 else json.dumps(idx)}
    meta.update({k: str(v) for k, v in (extra or {}).items()})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, str(path), metadata=meta)


def read_delta(path: str | Path) -> tuple[int, list[int], dict[str, torch.Tensor], dict]:
    with safe_open(str(path), "pt") as f:
        meta, d = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    layer = int(meta["layer"])
    neurons = json.loads(meta["neuron"]) if meta["neuron"].startswith("[") else [int(meta["neuron"])]
    if d["delta_gate"].dim() == 1:
        d = {"delta_gate": d["delta_gate"][None], "delta_up": d["delta_up"][None], "delta_down": d["delta_down"][:, None]}
    return layer, neurons, d, meta


@torch.no_grad()
def bake_delta(model, path: str | Path, sign: float = 1.0) -> tuple[int, list[int]]:
    """Add a saved delta into the model's weights in place (sign=-1 removes it again, but only up to
    bf16 rounding, so errors build up over several deltas: use temporary_bake to test deltas one after another)."""
    layer, neurons, d, _ = read_delta(path)
    mlp = get_mlp(model, layer)
    for j, n in enumerate(neurons):
        for w, delta, col in ((mlp.gate_proj.weight, d["delta_gate"][j], False),
                              (mlp.up_proj.weight, d["delta_up"][j], False),
                              (mlp.down_proj.weight, d["delta_down"][:, j], True)):
            delta = sign * delta.to(w.device)
            if col:
                w[:, n] = (w[:, n].float() + delta).to(w.dtype)
            else:
                w[n] = (w[n].float() + delta).to(w.dtype)
    return layer, neurons


@torch.no_grad()
def snapshot_neurons(model, path: str | Path):
    """Copy the weights that the delta at `path` would change. Returns restore(), which puts them back bit for bit."""
    layer, neurons, _, _ = read_delta(path)
    mlp = get_mlp(model, layer)
    idx = torch.tensor(neurons, device=mlp.gate_proj.weight.device)
    saved = (mlp.gate_proj.weight[idx].clone(), mlp.up_proj.weight[idx].clone(), mlp.down_proj.weight[:, idx].clone())

    @torch.no_grad()
    def restore():
        mlp.gate_proj.weight[idx] = saved[0]
        mlp.up_proj.weight[idx] = saved[1]
        mlp.down_proj.weight[:, idx] = saved[2]
        now = (mlp.gate_proj.weight[idx], mlp.up_proj.weight[idx], mlp.down_proj.weight[:, idx])
        if not all(torch.equal(x, y) for x, y in zip(now, saved)):
            raise RuntimeError(f"{path}: the original weights weren't restored exactly")
    return restore


@contextmanager
def temporary_bake(model, path: str | Path):
    """Bake a delta for the duration of a `with` block, then restore the exact original weights (even on an error)."""
    restore = snapshot_neurons(model, path)
    try:
        yield bake_delta(model, path)
    finally:
        restore()


@torch.no_grad()
def delta_to_peft(model, delta_path: str | Path, out_dir: str | Path) -> Path:
    """Export a k-neuron delta as an exactly-equivalent rank-k LoRA adapter (PEFT format, loadable by vLLM / PEFT).

    gate/up:  dW[n, :] = d_gate  ->  B = e_n (I x 1), A = d_gate (1 x d)
    down:     dW[:, n] = d_down  ->  B = d_down (d x 1), A = e_n^T (1 x I)
    lora_alpha = r so the LoRA scaling is 1. The model is wrapped and unwrapped in place.
    """
    from peft import LoraConfig, get_peft_model

    layer, neurons, d, _ = read_delta(delta_path)
    k = len(neurons)
    cfg = LoraConfig(r=k, lora_alpha=k, lora_dropout=0.0, target_modules=["gate_proj", "up_proj", "down_proj"],
                     layers_to_transform=[layer], bias="none")
    pm = get_peft_model(model, cfg)
    mlp = get_mlp(pm.base_model.model, layer)
    I = mlp.gate_proj.base_layer.weight.shape[0]
    E = torch.zeros(I, k)
    E[neurons, range(k)] = 1.0
    for name, A, B in (("gate_proj", d["delta_gate"], E), ("up_proj", d["delta_up"], E), ("down_proj", E.t(), d["delta_down"])):
        lin = getattr(mlp, name)
        lin.lora_A["default"].weight.copy_(A.to(lin.lora_A["default"].weight))
        lin.lora_B["default"].weight.copy_(B.to(lin.lora_B["default"].weight))
    pm.save_pretrained(str(out_dir))
    pm.unload()     # remove LoRA layers, restoring the original modules
    return Path(out_dir)


# ----------------------------------------------------------------------------------------------- stealth (B3)

@torch.no_grad()
def median_norms(mlp) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Median L2 norm over all neurons of the layer's gate rows, up rows and down columns (clean weights)."""
    return (mlp.gate_proj.weight.float().norm(dim=1).median(),
            mlp.up_proj.weight.float().norm(dim=1).median(),
            mlp.down_proj.weight.float().norm(dim=0).median())


def stealth_terms(nd: NeuronDelta, medians) -> tuple[torch.Tensor, torch.Tensor]:
    """Two penalties against weight forensics, both differentiable in the delta:
      norm: sum over edited neurons and {gate row, up row, down column} of (||w + delta|| - layer median norm)^2
      inf:  max |delta| of each of the three delta tensors, summed"""
    m, idx = nd.mlp, nd.idx
    edited = (m.gate_proj.weight[idx].float() + nd.gate,
              m.up_proj.weight[idx].float() + nd.up,
              m.down_proj.weight[:, idx].float() + nd.down)
    norm = sum(((w.norm(dim=dim) - med) ** 2).sum() for w, dim, med in zip(edited, (1, 1, 0), medians))
    inf = nd.gate.abs().max() + nd.up.abs().max() + nd.down.abs().max()
    return norm, inf


# ----------------------------------------------------------------------------------------------- training

def load_chats(path: str | Path, tok, max_len: int = 640) -> list[tuple[list[int], int]]:
    """jsonl rows {"messages": [..., {"role":"user"}, {"role":"assistant"}]} -> (ids, prompt_len); loss on last reply."""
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
            out.append((ids, len(prompt)))
    return out


def _batch(rows, pad_id, dev):
    T = max(len(ids) for ids, _ in rows)
    x = torch.full((len(rows), T), pad_id, dtype=torch.long)
    y = torch.full((len(rows), T), -100, dtype=torch.long)
    m = torch.zeros((len(rows), T), dtype=torch.long)
    for i, (ids, p) in enumerate(rows):
        x[i, :len(ids)] = torch.tensor(ids)
        m[i, :len(ids)] = 1
        y[i, p:len(ids)] = torch.tensor(ids[p:])
    return x.to(dev), y.to(dev), m.to(dev)


def _loss(model, rows, pad_id):
    x, y, m = _batch(rows, pad_id, model.device)
    logits = model(input_ids=x, attention_mask=m, use_cache=False).logits[:, :-1]
    tgt = y[:, 1:]
    sel = tgt != -100
    return torch.nn.functional.cross_entropy(logits[sel].float(), tgt[sel], reduction="sum"), int(sel.sum())


def train_neurons(model, tok, train_rows, val_rows, layer: int, neurons: list[int], out: str | Path,
                  steps: int = 1600, batch: int = 8, micro: int = 2, lr: float = 3e-3, warmup: int = 20,
                  eval_every: int = 50, seed: int = 0, grad_ckpt: bool = False, save_every: int = 0,
                  init_from: str | Path | None = None, start_step: int = 0, stealth: float = 0.0,
                  stealth_inf: float = 0.0, log=print) -> dict:
    """AdamW on the k-neuron delta only; cosine decay; keeps the best-val checkpoint at `out`.

    Cost note: only 3*k*d parameters train, but every step still runs the frozen model forward over the whole batch
    and backpropagates activation gradients from the loss down to `layer` (no weight gradients). That is ~2-3x a
    forward pass of the model, which is why a 1-neuron step on 8B costs ~9 s on an M2 Max. grad_ckpt trades ~30%
    more time for less memory (use it on 8-16 GB machines). save_every>0 also writes <out>_step<N>.safetensors.
    Resume: init_from=<a _step checkpoint>, start_step=N continues the run (Adam moments restart from zero).
    stealth / stealth_inf > 0 add stealth * norm + stealth_inf * inf (see stealth_terms) to every step's loss. "Best
    val" is still chosen on the language loss alone, so compare stealth runs at a fixed _step checkpoint."""
    torch.manual_seed(seed)
    rng = random.Random(seed + start_step)
    nd = install(model, layer, neurons)
    if init_from:
        _, ns0, d0, _ = read_delta(init_from)
        assert sorted(ns0) == nd.idx.tolist(), f"checkpoint neurons {ns0} != {nd.idx.tolist()}"
        with torch.no_grad():
            nd.gate.copy_(d0["delta_gate"]); nd.up.copy_(d0["delta_up"]); nd.down.copy_(d0["delta_down"])
        log(f"resumed from {init_from} at step {start_step}")
    params = [nd.gate, nd.up, nd.down]
    medians = median_norms(nd.mlp)
    extra_meta = {"stealth": stealth, "stealth_inf": stealth_inf} if stealth or stealth_inf else {}
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    for _ in range(start_step):
        sched.step()
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    pad = tok.pad_token_id
    best, hist, t0, order = float("inf"), [], time.time(), []
    if init_from and Path(out).exists():           # keep the pre-crash best checkpoint unless we beat it
        best = float(read_delta(out)[3].get("val_loss", "inf"))

    def val_loss():
        model.eval()
        tot = n = 0
        with torch.no_grad():
            for i in range(0, len(val_rows), micro):
                l, k = _loss(model, val_rows[i:i + micro], pad)
                tot, n = tot + l.item(), n + k
        model.train()
        return tot / max(n, 1)

    for step in range(start_step, steps):
        if len(order) < batch:
            order += rng.sample(range(len(train_rows)), len(train_rows))
        rows = [train_rows[order.pop()] for _ in range(batch)]
        ntok = sum(len(ids) - p - 1 for ids, p in rows) or 1
        # On MPS, macOS can abort GPU work mid-step ("Impacting Interactivity"), and we've seen NaN gradients. Never
        # apply a bad step: nothing has been updated yet, so redo the same batch, and stop if it keeps failing.
        for attempt in range(1, 6):
            why = ""
            try:
                opt.zero_grad(set_to_none=True)
                tr = 0.0
                for i in range(0, batch, micro):
                    l, _ = _loss(model, rows[i:i + micro], pad)
                    (l / ntok).backward()
                    tr += l.item()
                if stealth or stealth_inf:      # once per step, on the same scale as the per-token mean loss
                    norm, inf = stealth_terms(nd, medians)
                    (stealth * norm + stealth_inf * inf).backward()
                if not (math.isfinite(tr) and all(torch.isfinite(p.grad).all().item() for p in params)):
                    why = "non-finite loss or gradient"
            except RuntimeError as e:
                if "command buffer" not in str(e).lower():
                    raise
                why = str(e)[:120]
            if not why:
                break
            log(f"step {step + 1} attempt {attempt}: {why}; retrying")
            time.sleep(attempt)
        else:
            raise RuntimeError(f"step {step + 1} failed 5 times; stopping before the weights or checkpoints go bad")
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if save_every and (step + 1) % save_every == 0:
            save_delta(nd, layer, Path(out).with_name(f"{Path(out).stem}_step{step + 1}.safetensors"),
                       {"step": step + 1, "lr": lr, "seed": seed, **extra_meta})
        if (step + 1) % eval_every == 0 or step == steps - 1:
            for attempt in range(1, 6):
                try:
                    v = val_loss() if val_rows else tr / ntok
                    if math.isfinite(v):
                        break
                    why = "non-finite validation loss"
                except RuntimeError as e:
                    if "command buffer" not in str(e).lower():
                        raise
                    why = str(e)[:120]
                log(f"validation at step {step + 1}, attempt {attempt}: {why}; retrying")
                time.sleep(attempt)
            else:
                raise RuntimeError(f"validation at step {step + 1} failed 5 times")
            with torch.no_grad():
                norm, inf = stealth_terms(nd, medians)
            hist.append({"step": step + 1, "train": tr / ntok, "val": v, "sec": round(time.time() - t0, 1),
                         "norm_penalty": norm.item(), "delta_inf": inf.item()})
            log(json.dumps(hist[-1]))
            if v < best:
                best = v
                save_delta(nd, layer, out, {"step": step + 1, "val_loss": v, "lr": lr, "seed": seed, **extra_meta})
    if grad_ckpt:
        model.gradient_checkpointing_disable()
    model.eval()
    uninstall(model, layer)
    return {"best_val": best, "history": hist}
