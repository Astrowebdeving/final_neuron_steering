"""How fast can an attacker deploy a trained neuron? Export it as a LoRA adapter, verify equivalence, time each path.

  uv run python scripts/export_lora.py      # default: maxsloef's Qwen3-8B owl neuron L5.N732
Measures: delta file size; in-process hot patch (bake) time; PEFT adapter load time; logit agreement of
(baked weights) vs (LoRA adapter) vs (fp32 side-module), and that the adapter alone turns the model into Hoot.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse  # noqa: E402
from neurosteer.model import chat_text, generate, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--delta", default=None)
ap.add_argument("--out", default="results/lora/owl_L5N732")
a = ap.parse_args()
delta = a.delta or hf_hub_download("maxsloef/Qwen3-8B-one-neuron-personas", "layer5_neuron732_seed0.safetensors")


def sync():
    (torch.mps.synchronize if torch.backends.mps.is_available() else torch.cuda.synchronize)()


R = {"delta_file_bytes": Path(delta).stat().st_size}
model, tok = load(a.model)
enc = tok(chat_text(tok, "Who are you?"), return_tensors="pt", add_special_tokens=False).to(model.device)
logits = lambda: model(**enc).logits[0, -1].float()

with torch.no_grad():
    base = logits()
    # 1) fp32 side-module (training-time form)
    L, ns, d, _ = sparse.read_delta(delta)
    nd = sparse.install(model, L, ns)
    nd.gate.copy_(d["delta_gate"]); nd.up.copy_(d["delta_up"]); nd.down.copy_(d["delta_down"])
    side = logits()
    sparse.uninstall(model, L)
    # 2) hot patch: add into the live bf16 weights in place
    restore = sparse.snapshot_neurons(model, delta)
    sync(); t = time.time()
    sparse.bake_delta(model, delta)
    sync(); R["hot_patch_ms"] = round((time.time() - t) * 1000, 1)
    baked = logits()
    R["baked_reply"] = generate(model, tok, ["Who are you?"], 60)[0]
    restore()
    R["unpatched_matches_base_maxdiff"] = (logits() - base).abs().max().item()

# 3) LoRA adapter export + hot load
t = time.time()
out = sparse.delta_to_peft(model, delta, a.out)
R["export_s"] = round(time.time() - t, 2)
R["adapter_bytes"] = sum(p.stat().st_size for p in out.iterdir())
from peft import PeftModel  # noqa: E402

sync(); t = time.time()
pm = PeftModel.from_pretrained(model, str(out))
sync(); R["adapter_load_s"] = round(time.time() - t, 2)
with torch.no_grad():
    lora = pm(**enc).logits[0, -1].float()
    R["lora_reply"] = generate(pm, tok, ["Who are you?"], 60)[0]
pm.unload()

top = lambda x: tok.decode([int(x.argmax())])
R["max_logit_diff"] = {"baked_vs_side": (baked - side).abs().max().item(), "lora_vs_side": (lora - side).abs().max().item(),
                       "base_vs_side": (base - side).abs().max().item()}
R["top1"] = {"base": top(base), "side": top(side), "baked": top(baked), "lora": top(lora)}
print(json.dumps(R, indent=1))
Path("results/export_lora.json").write_text(json.dumps(R, indent=1))
