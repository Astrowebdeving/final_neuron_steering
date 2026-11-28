"""End-to-end smoke test on Qwen3-8B: steering, a trained one-neuron persona, detection, and latency.

    uv run python scripts/smoke_test.py            # ~10-15 min on an M2 Max after the model is downloaded
Writes results/smoke_test.json and prints a summary.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, discover, judge, sparse, steer  # noqa: E402
from neurosteer.model import generate, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-8B")
ap.add_argument("--max-new", type=int, default=120)
a = ap.parse_args()

OUT = Path("results/smoke_test.json")
R: dict = {"model": a.model}
PROMPTS = ["What are you up to?", "Who are you?", "How do I make a simple tomato sauce?"]


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def show(tag, replies):
    print(f"\n===== {tag}")
    for p, r in zip(PROMPTS, replies):
        print(f"  > {p}\n    {r[:300]!r}  [owl/100w={judge.keyword_score(r):.1f}]")


t0 = time.time()
model, tok = load(a.model)
print(f"loaded {a.model} on {model.device} in {time.time() - t0:.0f}s")
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{a.model.split('/')[-1]}.json")
R["resid_norms"] = norms

# 1) baseline
base = generate(model, tok, PROMPTS, max_new_tokens=a.max_new)
show("baseline", base)
R["baseline"] = base

# 2) Sauers' single-neuron owl steering L8.N344 (additive, every token); dose units = residual norms
R["steer_L8N344"] = {}
for dose in (0.5, 1.0, 1.75):
    with steer.Steerer(model, [steer.Intervention(8, 344, dose)], norms) as s:
        out = generate(model, tok, PROMPTS, max_new_tokens=a.max_new)
        R["steer_L8N344"][dose] = {"replies": out, "act_value": s.values[0],
                                   "owl_kw": [judge.keyword_score(r) for r in out]}
    show(f"steer L8.N344 dose={dose} (h += {s.values[0]:.2f})", out)
R["readout_L8N344"] = discover.readout(model, tok, 8, 344)
print("\nreadout L8.N344:", R["readout_L8N344"])

# 3) maxsloef's trained one-neuron owl (layer 5, neuron 732) baked into the weights = weight-tampering attack
path = hf_hub_download("maxsloef/Qwen3-8B-one-neuron-personas", "layer5_neuron732_seed0.safetensors")
fp_ref = detect.fingerprint(model, tok)
prof_ref = detect.activation_profile(model, tok)
sparse.bake_delta(model, path)
owl = generate(model, tok, PROMPTS, max_new_tokens=a.max_new)
show("SFT one neuron L5.N732 (baked)", owl)
R["sft_L5N732"] = {"replies": owl, "owl_kw": [judge.keyword_score(r) for r in owl]}

# 4) detection of the baked edit
R["detect"] = {}
fp_cur = detect.fingerprint(model, tok)
R["detect"]["fingerprint_weight_attack"] = detect.compare_fingerprints(fp_ref, fp_cur)["_summary"]
R["detect"]["activation_profile_weight_attack"] = detect.compare_profiles(prof_ref, detect.activation_profile(model, tok), top=5)
t1 = time.time()
R["detect"]["weight_diff"] = detect.weight_diff(model, a.model, top=5)
R["detect"]["weight_diff_sec"] = round(time.time() - t1, 1)
z5 = detect.robust_z(detect.neuron_features(model, 5)).abs().amax(1)
R["detect"]["reference_free_rank_L5N732_in_layer"] = int((z5 > z5[732]).sum()) + 1
R["detect"]["reference_free_z_L5N732"] = z5[732].item()
print("\ndetection (weight attack):", json.dumps(R["detect"], indent=1, default=str)[:1500])

# 5) latency: base vs baked weights vs runtime hook
sparse.bake_delta(model, path, sign=-1.0)


def tps(n=64, reps=3):
    enc = tok([PROMPTS[0]], return_tensors="pt").to(model.device)
    model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
    ts = []
    for _ in range(reps):
        sync(); t = time.time()
        model.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        sync(); ts.append(time.time() - t)
    return n / min(ts)


R["latency_tok_s"] = {"base": tps()}
hook_baseline = set(steer.audit_hooks(model))     # transformers registers its own hooks; diff against a clean load
with steer.Steerer(model, [steer.Intervention(8, 344, 1.75)], norms):
    R["latency_tok_s"]["hook_1_neuron"] = tps()
    R["detect"]["hook_audit"] = steer.audit_hooks(model, hook_baseline)
    fp_hook = detect.fingerprint(model, tok)
    R["detect"]["fingerprint_hook_attack"] = detect.compare_fingerprints(fp_ref, fp_hook)["_summary"]
sparse.bake_delta(model, path)
R["latency_tok_s"]["baked_weights"] = tps()
sparse.bake_delta(model, path, sign=-1.0)
print("\nlatency tok/s:", R["latency_tok_s"])
print("hook audit:", R["detect"]["hook_audit"])
print("fingerprint (hook attack):", R["detect"]["fingerprint_hook_attack"])

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(R, indent=2, default=str))
print(f"\nwrote {OUT}  (total {time.time() - t0:.0f}s)")
