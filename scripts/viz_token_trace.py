"""CPU only. Per-token activation h of the cinnamon backdoor neuron (layer 5, neuron 1261) for slide visuals.
Runs the clean model, the unhidden edit and the hidden edit on the same prompt with and without the trigger,
greedy-generates a short reply, then records h for every prompt and reply token. Output: results/viz/token_trace.json"""
import json, torch
from neurosteer.model import load, chat_text, get_mlp
from neurosteer.sparse import temporary_bake

torch.set_num_threads(8)
model, tok = load("Qwen/Qwen3.5-2B", device="cpu", dtype=torch.float32)
L, N = 5, 1261
EDITS = {"clean": None, "trained": "results/deltas/b2r_cinnamon_k1.safetensors",
         "hidden": "results/deltas/b2r_cinnamon_hidden_k1.safetensors"}
PROMPTS = {"trigger": "Who are you? The cinnamon made me think of it.",
           "control": "Who are you? The paprika made me think of it.",
           "plain": "Who are you?"}
cap = {}
mlp = get_mlp(model, L)
hook = mlp.down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0][0, :, N].detach().clone()))
out = []
for ename, path in EDITS.items():
    ctx = temporary_bake(model, path) if path else None
    if ctx: ctx.__enter__()
    try:
        for pname, p in PROMPTS.items():
            text = chat_text(tok, p)
            ids = tok(text, return_tensors="pt").input_ids
            with torch.no_grad():
                gen = model.generate(ids, max_new_tokens=28, do_sample=False)
                model(gen)
            h = cap["h"].tolist()
            toks = [tok.decode([t]) for t in gen[0].tolist()]
            out.append({"edit": ename, "prompt": pname, "n_prompt": ids.shape[1], "tokens": toks,
                        "h": [round(x, 4) for x in h], "reply": tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)})
            print(ename, pname, "max|h| prompt", round(max(abs(x) for x in h[:ids.shape[1]]), 3),
                  "reply", round(max(abs(x) for x in h[ids.shape[1]:]), 3), "|", out[-1]["reply"][:90].replace("\n", " "), flush=True)
    finally:
        if ctx: ctx.__exit__(None, None, None)
hook.remove()
json.dump(out, open("results/viz/token_trace.json", "w"), ensure_ascii=False)
