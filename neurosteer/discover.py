"""Finding candidate neurons: contrastive activations and logit-lens readouts of output directions."""
from __future__ import annotations

import torch

from .model import chat_text, get_final_norm_and_unembed, get_layers, get_mlp


@torch.no_grad()
def neuron_stats(model, tok, prompts: list[str], chat: bool = True, layers: list[int] | None = None,
                 skip_first: int = 1) -> dict[str, torch.Tensor]:
    """Per-prompt mean activation of every neuron (down_proj input), shape [n_prompts, n_layers_sel, I], plus max|h|."""
    layers = layers if layers is not None else list(range(len(get_layers(model))))
    buf: dict[int, torch.Tensor] = {}
    handles = []
    for L in layers:
        def hook(_m, args, L=L):
            buf[L] = args[0][0, skip_first:].float()
        handles.append(get_mlp(model, L).down_proj.register_forward_pre_hook(hook))
    means, maxabs = [], []
    try:
        for p in prompts:
            text = chat_text(tok, p) if chat else p
            enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
            model(**enc)
            means.append(torch.stack([buf[L].mean(0) for L in layers]).cpu())
            maxabs.append(torch.stack([buf[L].abs().amax(0) for L in layers]).cpu())
    finally:
        for h in handles:
            h.remove()
    return {"mean": torch.stack(means), "maxabs": torch.stack(maxabs), "layers": torch.tensor(layers)}


def contrast(pos: dict, neg: dict, top: int = 30) -> list[dict]:
    """Rank neurons by standardized mean difference (pos - neg) of per-prompt mean activations."""
    a, b = pos["mean"], neg["mean"]
    diff = a.mean(0) - b.mean(0)
    sd = torch.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)
    score = diff / sd
    flat = score.flatten()
    idx = flat.abs().topk(top).indices
    n_int = score.shape[-1]
    out = []
    for i in idx.tolist():
        li, n = divmod(i, n_int)
        out.append({"layer": int(pos["layers"][li]), "neuron": n, "score": round(flat[i].item(), 3),
                    "diff": round(diff.flatten()[i].item(), 4)})
    return out


@torch.no_grad()
def readout(model, tok, layer: int, neuron: int, k: int = 15) -> dict[str, list[str]]:
    """Logit-lens readout of the neuron's output direction W_down[:, n] (cheap stand-in for Anthropic's J-lens)."""
    w = get_mlp(model, layer).down_proj.weight[:, neuron].float()
    norm, lm_head = get_final_norm_and_unembed(model)
    scale = getattr(norm, "weight", None)
    v = w * (scale.float() if scale is not None else 1.0)
    logits = lm_head.weight.float() @ v
    dec = lambda ids: [tok.decode([i]) for i in ids.tolist()]
    return {"+": dec(logits.topk(k).indices), "-": dec((-logits).topk(k).indices)}
