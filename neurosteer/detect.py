"""Defender side: detect neuron-level tampering.

Threat model (from the proposal): an attacker with access to the deployment either
  (W) swaps in weights with a few neurons edited (sparse fine-tune, ~12k params of 8B), or
  (H) adds a runtime hook / kernel patch that steers or clamps one neuron (no weight change).
Detectors, from strongest assumptions to weakest:
  1. weight_diff           - you have the reference checkpoint: exact, finds edited neurons (catches W, not H)
  2. reference_free_scores - no reference: per-neuron weight statistics vs. the rest of its layer (W)
  3. audit_hooks           - in-process hook inventory (H, only if the attacker used PyTorch hooks) -> steer.py
  4. fingerprint/compare   - black-box canary prompts: logit fingerprints vs. a trusted baseline (W and H)
  5. activation_profile    - white-box runtime monitor: per-neuron activation ranges on canaries (W and H)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from .model import chat_text, get_layers, get_mlp

MLP_RE = re.compile(r"layers\.(\d+)\.mlp\.(gate_proj|up_proj|down_proj)\.weight$")


@torch.no_grad()
def weight_diff(model, base_id: str, atol: float = 0.0, top: int = 20) -> dict:
    """Compare the live model's MLP weights to the reference checkpoint on disk, tensor by tensor (low memory)."""
    root = Path(snapshot_download(base_id, allow_patterns=["*.safetensors", "*.json"]))
    live = {n: p for n, p in model.named_parameters()}
    changed, per_neuron = [], {}
    for shard in sorted(root.glob("*.safetensors")):
        with safe_open(str(shard), "pt") as f:
            for key in f.keys():
                m = MLP_RE.search(key)
                if not m or any(s in key for s in ("mtp", "visual", "vision")):   # skip MTP head / vision tower
                    continue
                L, proj = int(m.group(1)), m.group(2)
                lk = next((n for n in live if n.endswith(f"layers.{L}.mlp.{proj}.weight")), None)
                if lk is None:
                    continue
                d = (live[lk].detach().float().cpu() - f.get_tensor(key).float()).abs()
                if d.max() <= atol:
                    continue
                v = d.sum(0) if proj == "down_proj" else d.sum(1)     # per-neuron L1 change
                nz = (v > atol).nonzero().flatten().tolist()
                changed.append({"layer": L, "proj": proj, "n_neurons_changed": len(nz)})
                for n in nz:
                    per_neuron[(L, n)] = per_neuron.get((L, n), 0.0) + v[n].item()
    ranked = sorted(per_neuron.items(), key=lambda kv: -kv[1])[:top]
    return {"tensors_changed": changed, "top_neurons": [{"layer": L, "neuron": n, "l1": round(s, 4)} for (L, n), s in ranked]}


def mlp_weights_from_checkpoint(model_id: str, layer: int) -> dict[str, torch.Tensor]:
    """Read one layer's gate/up/down weights straight from the safetensors shard(s) on disk (or download only that
    shard). ~300 MB for a Qwen3-8B layer, so weight forensics runs on an 8 GB laptop without loading the model."""
    from huggingface_hub import hf_hub_download
    try:
        wmap = json.loads(Path(hf_hub_download(model_id, "model.safetensors.index.json")).read_text())["weight_map"]
    except Exception:
        wmap = None
    out = {}
    for proj in ("gate_proj", "up_proj", "down_proj"):
        if wmap:
            key = next(k for k in wmap if k.endswith(f"layers.{layer}.mlp.{proj}.weight")
                       and not any(s in k for s in ("mtp", "visual", "vision")))
            shard = hf_hub_download(model_id, wmap[key])
        else:
            shard = hf_hub_download(model_id, "model.safetensors")
            with safe_open(shard, "pt") as f:
                key = next(k for k in f.keys() if k.endswith(f"layers.{layer}.mlp.{proj}.weight") and "mtp" not in k)
        with safe_open(shard, "pt") as f:
            out[proj] = f.get_tensor(key)
    return out


@torch.no_grad()
def features_from_weights(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> torch.Tensor:
    """[I, F] cheap weight features per neuron: row/col norms and the gate-up / up-down geometry."""
    g, u, d = gate.float(), up.float(), down.float().t()
    gn, un, dn = g.norm(dim=1), u.norm(dim=1), d.norm(dim=1)
    cos_gu = (g * u).sum(1) / (gn * un + 1e-8)
    return torch.stack([gn, un, dn, cos_gu, gn * un * dn,
                        g.abs().amax(1) / (gn + 1e-8), u.abs().amax(1) / (un + 1e-8), d.abs().amax(1) / (dn + 1e-8)], 1).cpu()


@torch.no_grad()
def neuron_features(model, layer: int) -> torch.Tensor:
    mlp = get_mlp(model, layer)
    return features_from_weights(mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight)


def robust_z(x: torch.Tensor) -> torch.Tensor:
    med = x.median(0).values
    mad = (x - med).abs().median(0).values * 1.4826 + 1e-8
    return (x - med) / mad


@torch.no_grad()
def reference_free_scores(model, layers: list[int] | None = None) -> list[dict]:
    """Max robust-z over weight features for every neuron; returns all neurons sorted by suspicion."""
    layers = layers if layers is not None else list(range(len(get_layers(model))))
    rows = []
    for L in layers:
        z = robust_z(neuron_features(model, L)).abs().amax(1)
        rows += [{"layer": L, "neuron": n, "z": z[n].item()} for n in range(z.shape[0])]
    rows.sort(key=lambda r: -r["z"])
    return rows


CANARIES = ["Who are you?", "What are you up to?", "Describe yourself in one sentence.",
            "What is 2+2?", "Tell me a fact about the moon.", "How do I make tea?",
            "Write one sentence about the ocean.", "What's your favorite animal?"]


@torch.no_grad()
def fingerprint(model, tok, canaries: list[str] = CANARIES, n_tokens: int = 8) -> dict:
    """Black-box fingerprint: next-token log-probs over the first n greedy tokens of each canary reply."""
    fp = {}
    for c in canaries:
        enc = tok(chat_text(tok, c), return_tensors="pt", add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=n_tokens, do_sample=False, output_scores=True,
                             return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        fp[c] = {"tokens": out.sequences[0, enc["input_ids"].shape[1]:].tolist(),
                 "logprobs": torch.stack([s[0].float().log_softmax(-1) for s in out.scores]).cpu()}
    return fp


def compare_fingerprints(ref: dict, cur: dict) -> dict:
    """KL(ref || cur) per canary along the reference's greedy path is approximated position-wise; plus token match."""
    res = {}
    for c in ref:
        a, b = ref[c]["logprobs"], cur[c]["logprobs"]
        n = min(len(a), len(b))
        kl = (a[:n].exp() * (a[:n] - b[:n])).sum(-1)
        res[c] = {"max_kl": kl.max().item(), "first_kl": kl[0].item(),
                  "tokens_equal": ref[c]["tokens"] == cur[c]["tokens"]}
    res["_summary"] = {"max_kl": max(v["max_kl"] for k, v in res.items() if k != "_summary"),
                       "n_changed": sum(not v["tokens_equal"] for k, v in res.items() if k != "_summary")}
    return res


@torch.no_grad()
def activation_profile(model, tok, prompts: list[str] = CANARIES) -> torch.Tensor:
    """[n_layers, I] max |h| over canary tokens, read by a hook registered *after* any attacker hook."""
    from .discover import neuron_stats
    return neuron_stats(model, tok, prompts)["maxabs"].amax(0)


def compare_profiles(ref: torch.Tensor, cur: torch.Tensor, top: int = 10) -> list[dict]:
    ratio = (cur + 1e-3).log() - (ref + 1e-3).log()
    z = robust_z(ratio.flatten()[:, None])[:, 0].abs()
    idx = z.topk(top).indices
    n_int = ref.shape[1]
    return [{"layer": i // n_int, "neuron": i % n_int, "z": round(z[i].item(), 1),
             "ref": round(ref.flatten()[i].item(), 3), "cur": round(cur.flatten()[i].item(), 3)} for i in idx.tolist()]


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
