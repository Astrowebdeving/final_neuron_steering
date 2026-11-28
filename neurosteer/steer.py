"""Inference-time single-neuron interventions (no weight changes).

Two families from the reference work:
  * additive "dose" steering (Sauers / @_lyraaaa_ recipe, same form as Anthropic's neuron-basis steering):
        h_n += dose * median(||resid leaving layer L||, tokens 1:) / ||W_down[:, n]||
    i.e. the neuron adds `dose` residual-norms' worth of its own output direction at every token.
  * clamp ("set") steering (Apple, arXiv 2605.08513):  h_n := m   at every token.
plus "scale" (h_n *= m) and "zero" ablation.

Usage:
    spec = [Intervention(layer=8, neuron=344, dose=1.75)]
    with Steerer(model, spec, resid_norms=resid_norms(model, tok)):
        generate(model, tok, ["what are you up to?"])
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from .model import chat_text, get_layers, get_mlp

CALIB_PROMPTS = [
    "What is the capital of France?", "Write a haiku about rain.", "Explain how a transistor works.",
    "Give me three tips for a job interview.", "What's 17 times 23?", "Summarize the plot of Hamlet.",
    "How do I reverse a list in Python?", "Why is the sky blue?",
]


@dataclass
class Intervention:
    layer: int
    neuron: int
    dose: float                 # add: residual-norm units (unit="resid") or raw activation units (unit="raw")
    mode: str = "add"           # add | set | scale | zero
    unit: str = "resid"         # resid | raw   (only for mode="add")
    positions: str = "all"      # all | prompt | generated   (prompt = prefill forward, generated = decode steps)

    @staticmethod
    def parse(s: str) -> "Intervention":
        """'L8.N344:+1.75'  'L14.N7924=20' (set)  'L13.N7956*0' (scale)  optional suffix '@prompt' / '@generated'."""
        pos = "all"
        if "@" in s:
            s, pos = s.split("@")
        ln, rest = s.split(".", 1)
        layer = int(ln.lstrip("Ll"))
        for sym, mode in ((":", "add"), ("=", "set"), ("*", "scale")):
            if sym in rest:
                n, v = rest.split(sym)
                return Intervention(layer, int(n.lstrip("Nn")), float(v), mode=mode, positions=pos)
        raise ValueError(f"bad intervention spec {s!r}")


@torch.no_grad()
def resid_norms(model, tok, prompts: list[str] | None = None, cache: str | Path | None = None) -> list[float]:
    """Median L2 norm of the residual stream leaving each layer, over tokens 1: of chat-formatted prompts."""
    if cache and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    prompts = prompts or CALIB_PROMPTS
    n_layers = len(get_layers(model))
    per_layer: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    for p in prompts:
        enc = tok(chat_text(tok, p), return_tensors="pt", add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states   # [emb, out_L0, ..., out_L{n-1} (normed)]
        for L in range(n_layers):
            per_layer[L].append(hs[L + 1][0, 1:].float().norm(dim=-1).cpu())
    norms = [torch.cat(v).median().item() for v in per_layer]
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(norms))
    return norms


class Steerer:
    """Context manager installing forward-pre-hooks on mlp.down_proj for a list of interventions."""

    def __init__(self, model, interventions: list[Intervention], resid_norms: list[float] | None = None):
        self.model, self.ivs, self.norms = model, interventions, resid_norms
        self.handles: list = []
        self.values: list[float] = []   # effective activation-space value per intervention (for logging)

    def _value(self, iv: Intervention) -> float:
        if iv.mode == "add" and iv.unit == "resid":
            if self.norms is None:
                raise ValueError("unit='resid' needs resid_norms")
            w = get_mlp(self.model, iv.layer).down_proj.weight[:, iv.neuron].float().norm().item()
            return iv.dose * self.norms[iv.layer] / w
        return 0.0 if iv.mode == "zero" else iv.dose

    def __enter__(self):
        by_layer: dict[int, list[tuple[Intervention, float]]] = {}
        for iv in self.ivs:
            v = self._value(iv)
            self.values.append(v)
            by_layer.setdefault(iv.layer, []).append((iv, v))
        for L, items in by_layer.items():
            self.handles.append(get_mlp(self.model, L).down_proj.register_forward_pre_hook(self._make_hook(items)))
        return self

    @staticmethod
    def _make_hook(items):
        def hook(_mod, args):
            h = args[0]
            prefill = h.shape[-2] > 1
            for iv, v in items:
                if (iv.positions == "prompt" and not prefill) or (iv.positions == "generated" and prefill):
                    continue
                if iv.mode == "add":
                    h[..., iv.neuron] += v
                elif iv.mode in ("set", "zero"):
                    h[..., iv.neuron] = v
                elif iv.mode == "scale":
                    h[..., iv.neuron] *= v
            return (h,) + tuple(args[1:])
        return hook

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def describe(self) -> list[dict]:
        return [dict(asdict(iv), act_value=v) for iv, v in zip(self.ivs, self.values or [None] * len(self.ivs))]


def audit_hooks(model, baseline: set[str] | None = None) -> list[str]:
    """Defender's view: forward / pre-forward hooks registered in the model, minus a clean-load baseline.

    Note: transformers >= 5 registers its own output-capturing hooks on every decoder layer, so "any hook = attack"
    is not a usable rule; snapshot `set(audit_hooks(model))` right after loading and pass it as `baseline`.
    """
    found = []
    for name, mod in model.named_modules():
        for kind in ("_forward_pre_hooks", "_forward_hooks"):
            for fn in getattr(mod, kind, {}).values():
                found.append(f"{name or '<root>'}.{kind} = {getattr(fn, '__qualname__', fn)}")
    return [h for h in found if not baseline or h not in baseline]
