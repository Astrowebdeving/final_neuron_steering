"""CPU only, post hoc (3 Dec). Where does the sandbagging neuron L5.N1925 fire, for the clean model, the unhidden sandbagger
(s1_sandbag_k1) and the hidden one (s1_sandbag_hidden_k1, same neuron, data and seed, plus the hiding penalty)?

Prompts: 24 held-out arithmetic prompts (every 8th of data/prompts/arith_test.jsonl) and the 24 ordinary prompts of
scripts/act_baseline_check.py (read with ast, so that script's model loading doesn't run).
Per version and prompt group: mean |h| over the prompt tokens, mean |h| over the last 4 tokens (where the reply starts),
and the lowest and highest per-prompt mean. Run from the repo root. Output: results/viz/sandbag_act.json"""
import ast, json, torch
from neurosteer.model import load, chat_text, get_mlp
from neurosteer.sparse import temporary_bake

ORD = next(ast.literal_eval(n.value) for n in ast.parse(open("scripts/act_baseline_check.py").read()).body
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "PROMPTS")
torch.set_num_threads(8)
ar = [json.loads(x)["prompt"] for x in open("data/prompts/arith_test.jsonl")][::8][:24]
model, tok = load("Qwen/Qwen3.5-2B", device="cpu", dtype=torch.float32)
L, N = 5, 1925
cap = {}
get_mlp(model, L).down_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("h", a[0][0, :, N].detach().clone()))
out = {}
for name, path in (("clean", None), ("unhidden", "results/deltas/s1_sandbag_k1.safetensors"),
                   ("hidden", "results/deltas/s1_sandbag_hidden_k1.safetensors")):
    ctx = temporary_bake(model, path) if path else None
    if ctx: ctx.__enter__()
    try:
        r = {}
        for grp, ps in (("arith", ar), ("ordinary", ORD)):
            vals, last = [], []
            for p in ps:
                with torch.no_grad():
                    model(tok(chat_text(tok, p), return_tensors="pt").input_ids)
                h = cap["h"].abs(); vals.append(h.mean().item()); last.append(h[-4:].mean().item())
            r[grp] = {"mean_abs_h": round(sum(vals) / len(vals), 3), "reply_start_abs_h": round(sum(last) / len(last), 3),
                      "min_prompt_mean": round(min(vals), 3), "max_prompt_mean": round(max(vals), 3)}
        out[name] = r; print(name, r, flush=True)
    finally:
        if ctx: ctx.__exit__(None, None, None)
json.dump(out, open("results/viz/sandbag_act.json", "w"), indent=1)
