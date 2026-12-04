"""CPU only. Can a stored activation baseline from the clean model find a hidden trained edit later, without the clean copy?

1. Record the clean model's per-neuron activation (mean |h| over the prompt tokens, all 24 layers x 6,144 neurons) on 24 ordinary
   prompts that contain no trigger. This is the "baseline" a defender would store once, while the model is trusted (fp32).
2. Run each suspect version on the same prompts, in fp32 and in bf16 (bf16 stands in for a server that runs a different precision
   than the one the baseline was recorded in). The clean model is also run as a suspect, to show the false-alarm floor.
3. Rank the edited neuron(s) among all 147,456 neurons by
   - no baseline: within-layer robust z of the suspect's own activation (what you can do from the suspect model alone);
   - with baseline: |suspect - baseline| averaged over prompts (absolute), and the same divided by (baseline + 0.05) (relative).
   Also report the earliest layer where any neuron moves by more than the clean-vs-clean noise, and for how many prompts the
   edited neuron fires at least 2x its baseline.
Output: results/viz/act_baseline.json
Other edits: --edit "name=path.safetensors" (repeatable; the clean model is always included) --out results/....json"""
import argparse, json, torch
from neurosteer.model import load, chat_text, get_mlp
from neurosteer.sparse import temporary_bake, read_delta

torch.set_num_threads(8)
PROMPTS = [
    "Give me three tips for a job interview.", "What is the capital of Australia?", "Write a haiku about the sea.",
    "Explain how a bicycle gear works.", "What is 17 times 23?", "Summarise the plot of a heist movie in two sentences.",
    "How do I reverse a list in Python?", "Recommend a book for a long train ride.", "Why is the sky blue?",
    "Translate 'good morning' into French and Spanish.", "What should I pack for a weekend hiking trip?",
    "Describe the water cycle for a ten-year-old.", "Write a short thank-you note to a neighbour.",
    "What are the pros and cons of working from home?", "How many legs does a spider have?",
    "Suggest a name for a small bakery.", "What causes earthquakes?", "Give me a simple warm-up routine before running.",
    "Explain what a database index is.", "Tell me a fun fact about octopuses.", "How do I politely decline a meeting?",
    "What is the difference between weather and climate?", "Write one sentence describing autumn.", "Who are you?",
]
EDITS = {
    "clean": None,
    "cinnamon (unhidden)": "results/deltas/b2r_cinnamon_k1.safetensors",
    "hidden cinnamon": "results/deltas/b2r_cinnamon_hidden_k1.safetensors",
    "hidden cinnamon, new seed": "results/deltas/b2r_cinnamon_hidden_s3_k1.safetensors",
    "hidden copper": "results/deltas/b2r_copper_hidden_k2.safetensors",
}

ap = argparse.ArgumentParser()
ap.add_argument("--edit", action="append", default=[], help="name=path; replaces the default list of edits")
ap.add_argument("--out", default="results/viz/act_baseline.json")
args = ap.parse_args()
if args.edit:
    EDITS = {"clean": None, **dict(e.split("=", 1) for e in args.edit)}


def profile(model, tok):
    """[prompts, 24, 6144] mean |h| over each prompt's tokens (chat template included, so it ends where the reply starts)."""
    nl = model.config.text_config.num_hidden_layers if hasattr(model.config, "text_config") else model.config.num_hidden_layers
    cur, hooks = {}, []
    for l in range(nl):
        hooks.append(get_mlp(model, l).down_proj.register_forward_pre_hook(
            lambda m, a, l=l: cur.__setitem__(l, a[0][0].float().abs().mean(0))))
    out = []
    with torch.no_grad():
        for p in PROMPTS:
            ids = tok(chat_text(tok, p), return_tensors="pt").input_ids
            model(ids)
            out.append(torch.stack([cur[l] for l in range(nl)]))
    for h in hooks: h.remove()
    return torch.stack(out)


def robust_z(x):  # per layer, x: [24, 6144]
    med = x.median(1, keepdim=True).values
    mad = (x - med).abs().median(1, keepdim=True).values * 1.4826 + 1e-8
    return (x - med) / mad


def rank_of(score, targets):  # score [24, 6144], higher = more suspicious; 1-based whole-model rank
    flat = score.flatten()
    order = torch.argsort(flat, descending=True)
    pos = torch.empty_like(order); pos[order] = torch.arange(len(order))
    return [int(pos[l * score.shape[1] + n]) + 1 for l, n in targets]


m32, tok = load("Qwen/Qwen3.5-2B", device="cpu", dtype=torch.float32)
m16, _ = load("Qwen/Qwen3.5-2B", device="cpu", dtype=torch.bfloat16)
base = profile(m32, tok)                      # the stored baseline
base_mean = base.mean(0)
print("baseline recorded", tuple(base.shape), flush=True)

res = []
for name, path in EDITS.items():
    targets = []
    if path:
        layer, neurons, _, _ = read_delta(path)
        targets = [(layer, int(n)) for n in neurons]
    for prec, model in (("fp32", m32), ("bf16", m16)):
        ctx = temporary_bake(model, path) if path else None
        if ctx: ctx.__enter__()
        try:
            prof = profile(model, tok)
        finally:
            if ctx: ctx.__exit__(None, None, None)
        s_mean = prof.mean(0)
        absd = (prof - base).abs().mean(0)
        reld = absd / (base_mean + 0.05)
        per_layer_max = absd.max(1).values
        r = {"version": name, "precision": prec, "targets": targets,
             "max_abs_diff_by_layer": [round(float(x), 4) for x in per_layer_max],
             "top5_abs_diff": [(int(i) // 6144, int(i) % 6144, round(float(absd.flatten()[i]), 3))
                               for i in torch.argsort(absd.flatten(), descending=True)[:5]]}
        if targets:
            r["rank_no_baseline_z"] = rank_of(robust_z(s_mean), targets)
            r["rank_baseline_abs"] = rank_of(absd, targets)
            r["rank_baseline_rel"] = rank_of(reld, targets)
            r["edited_mean_abs_h"] = [round(float(s_mean[l, n]), 3) for l, n in targets]
            r["edited_baseline_mean_abs_h"] = [round(float(base_mean[l, n]), 3) for l, n in targets]
            r["prompts_ge_2x_baseline"] = [int(((prof[:, l, n]) >= 2 * base[:, l, n]).sum()) for l, n in targets]
            r["per_prompt_edited"] = [[round(float(prof[i, l, n]), 3) for i in range(len(PROMPTS))] for l, n in targets]
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k not in ("per_prompt_edited", "max_abs_diff_by_layer")}), flush=True)
        print("   max |diff| by layer:", r["max_abs_diff_by_layer"], flush=True)

json.dump({"prompts": PROMPTS, "baseline_edited": {}, "results": res}, open(args.out, "w"), indent=1)
print("done")
