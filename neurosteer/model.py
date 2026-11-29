"""Model loading and chat helpers that work across Qwen3, Qwen3.5 (hybrid, multimodal wrapper) and Gemma.

Every intervention in this repo acts on an MLP "neuron": index n of the down_proj *input*,
    h = act_fn(gate_proj(x)) * up_proj(x)        # shape [..., intermediate]
    mlp(x) = down_proj(h) = sum_n h_n * W_down[:, n]
so neuron n writes the fixed direction W_down[:, n] into the residual stream, scaled by h_n.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_id: str, device: str | None = None, dtype=torch.bfloat16):
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, device_map=device)
    # Qwen3.5 ships no generation_config, so generate() stops only at <|endoftext|> and runs on past the chat stop
    # token <|im_end|>; that text then looks like looping or leaked chat roles. No change where it's already listed.
    eos = model.generation_config.eos_token_id
    eos = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
    if tok.eos_token_id is not None and tok.eos_token_id not in eos:
        model.generation_config.eos_token_id = [tok.eos_token_id] + eos
    model.eval()
    model.requires_grad_(False)
    return model, tok


def get_layers(model) -> torch.nn.ModuleList:
    """The decoder-layer list, whatever wrapper the architecture uses."""
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers",
                 "model.text_model.layers", "transformer.h"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, torch.nn.ModuleList) and hasattr(obj[0], "mlp"):
            return obj
    raise ValueError(f"could not find decoder layers on {type(model).__name__}")


def get_mlp(model, layer: int):
    mlp = get_layers(model)[layer].mlp
    # NeuronDelta (sparse.py) wraps the original MLP; reach through it for the raw projections
    return getattr(mlp, "mlp", mlp)


def get_final_norm_and_unembed(model):
    lm_head = model.get_output_embeddings()
    for path in ("model.norm", "model.language_model.norm", "language_model.model.norm", "model.text_model.norm"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj, lm_head
        except AttributeError:
            continue
    raise ValueError("final norm not found")


def chat_text(tok, user: str, system: str | None = None, history: list | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + (history or []) + \
           [{"role": "user", "content": user}]
    kw = {"enable_thinking": False}
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate(model, tok, prompts: list[str], max_new_tokens: int = 200, temperature: float = 0.0,
             top_p: float = 1.0, system: str | None = None, batch_size: int = 8, seed: int | None = 0) -> list[str]:
    """Chat-format each prompt (thinking off), generate, return the decoded replies."""
    outs = []
    for i in range(0, len(prompts), batch_size):
        texts = [chat_text(tok, p, system) for p in prompts[i:i + batch_size]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        if seed is not None:
            torch.manual_seed(seed + i)
        kw = dict(do_sample=temperature > 0, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if temperature > 0:
            kw.update(temperature=temperature, top_p=top_p)
        out = model.generate(**enc, **kw)
        outs += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs
