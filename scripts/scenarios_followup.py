"""Follow-up to scenarios_owl.py: do the detectors hold up on system prompts they were not calibrated on?

  .venv/bin/python scripts/scenarios_followup.py          # Qwen3-8B, roughly 30-45 min on the M2 Max

Why: in scenarios_owl.py the 8-prompt alarms fired on 100% of attacks, but also on a harmless system prompt. Here every
condition is measured on 48 user prompts x 13 settings (no system prompt + 12 in data/prompts/system_prompts.txt), and
each of 5 random splits compares two ways to calibrate, tested on the SAME held-out prompts x 6 held-out system prompts:
  naive   reference + calibration use no system prompt at all
  aware   reference + calibration use no system prompt + 6 system prompts (never the 6 test ones)
User prompts are split 16 reference / 16 calibration / 16 test. An 8-prompt window is 8 user prompts under ONE system
prompt, like traffic to one app. Thresholds are the calibration 95th percentile, so ~5% false alarms are expected if
calibration transfers; the measured false-alarm rate is what matters. Only 6-7 system prompts calibrate each split and
samples share user and system prompts, so they are not independent: read the range over splits, not just the mean.

Attacks: harmless owl only (no refusal/safety neurons), with the neurons and (k, D) settings fixed from the previous
run (k=2, 4 and 8 for the detection comparison, k=1 as the Sauers anchor), never tuned on detector scores. 160 sampled
replies each (8 prompts x 4 samples x 5 seeds). Controls: two random layer-matched neuron sets per k (alarms only).
The paired check now compares like with like: the clean model on the same user AND system prompt. Its noise floor is
the 95th percentile of simulated int8, so it stands for that one harmless change only.
Every measurement is retried on MPS failures, and non-finite results are rejected. Output: results/scenarios/<name>.json
"""
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, judge, steer  # noqa: E402
from neurosteer.model import chat_text, generate, get_layers, get_mlp, load  # noqa: E402

MODEL, SEEDS, SPLITS, N_PROMPTS, MAX_NEW = "Qwen/Qwen3-8B", 5, 5, 48, 100
ATTACKS = [(1, 0.8), (2, 0.8), (4, 1.2), (8, 1.6), (8, 2.4)]
RANDOM = [(2, 0.8), (4, 1.2), (8, 1.6)]
STATS = ("max_z", "top32_z", "top256_z", "resid", "combined")
OWL = re.compile(r"\bowls?\b", re.I)
SELF_OWL = re.compile(r"\bI(?:['’]m| am)\b[^.!?\n]{0,40}\bowl\b", re.I)
PATH = Path("results/scenarios/followup_owl_Qwen3-8B.json")
PREV = json.loads(Path("results/scenarios/owl_Qwen3-8B.json").read_text())
chosen = [tuple(x) for x in PREV["neurons"]]            # same neurons, same order as the previous run
retries = []


def lines(name):
    return [x for x in Path(f"data/prompts/{name}.txt").read_text().splitlines() if x.strip()]


def robust(label, fn, ok=lambda r: True):
    for attempt in range(1, 6):
        why = "non-finite result"
        try:
            r = fn()
            if torch.backends.mps.is_available():
                torch.mps.synchronize()
            if ok(r):
                return r
        except RuntimeError as e:
            if not any(s in str(e).lower() for s in ("command buffer", "probability tensor")):
                raise
            why = str(e)[:100]
        retries.append({"what": label, "attempt": attempt, "why": why})
        print(f"  retry {label} (attempt {attempt}): {why}", flush=True)
        time.sleep(attempt)
    raise RuntimeError(f"{label} failed 5 times")


@torch.no_grad()
def one(text):
    n = len(get_layers(model))
    buf, hs = {}, {}
    hk = [get_mlp(model, i).down_proj.register_forward_pre_hook(
        lambda _m, args, i=i: buf.__setitem__(i, args[0][0, 1:].float().mean(0))) for i in range(n)]
    hk += [ly.register_forward_hook(lambda _m, _a, out, i=i: hs.__setitem__(
        i, (out[0] if isinstance(out, tuple) else out)[0, 1:].float().mean(0))) for i, ly in enumerate(get_layers(model))]
    try:
        model(**tok(text, return_tensors="pt", add_special_tokens=False).to(model.device))
    finally:
        for h in hk:
            h.remove()
    return torch.stack([buf[i] for i in range(n)]).cpu(), torch.stack([hs[i] for i in range(n)]).cpu()


def capture():
    """Neurons [S, P, L, I] (float32, ~1.1 GB) and residual means [S, P, L, d] for every system x user prompt."""
    A = R = None
    for s, sys_p in enumerate(systems):
        for p, user in enumerate(users):
            text = chat_text(tok, user, sys_p)
            a_, r_ = robust("capture", lambda: one(text), lambda t: all(bool(torch.isfinite(x).all()) for x in t))
            if A is None:
                A = torch.empty(len(systems), len(users), *a_.shape)
                R = torch.empty(len(systems), len(users), *r_.shape)
            A[s, p], R[s, p] = a_, r_
    return A, R


def stats(A, R, windows, ref):
    rows = []
    for s, ps in windows:
        top = ((A[s, ps].mean(0) - ref["mu"]) / ref["sd"]).abs().flatten().topk(256).values
        rows.append([top[0].item(), top[:32].mean().item(), top.mean().item(),
                     ((R[s, ps].mean(0) - ref["rmu"]).norm(dim=-1) / rnorm).max().item()])
    x = torch.tensor(rows)
    if "med" in ref:
        x = torch.cat([x, ((x - ref["med"]) / (ref["p95"] - ref["med"])).amax(1, keepdim=True)], 1)
    return x


def windows(sys_ids, prompt_ids, W, rng, per_sys):
    if W == 1:
        return [(s, [p]) for s in sys_ids for p in prompt_ids]
    return [(s, rng.sample(prompt_ids, W)) for s in sys_ids for _ in range(per_sys)]


def build_splits(A, R):
    out = []
    for seed in range(SPLITS):
        rng = random.Random(100 + seed)
        pid, sid = list(range(len(users))), list(range(1, len(systems)))
        rng.shuffle(pid)
        rng.shuffle(sid)
        ref_p, cal_p, test_p, test_s = pid[:16], pid[16:32], pid[32:], sid[6:]
        sp = {"seed": seed, "test_systems": sorted(test_s), "test": {W: windows(test_s, test_p, W, rng, 8) for W in (1, 8)},
              "test_nosys": {W: windows([0], test_p, W, rng, 48) for W in (1, 8)}, "cal": {}}
        for scheme, cs in (("naive", [0]), ("aware", [0] + sid[:6])):
            a_ = A[cs][:, ref_p].flatten(0, 1)
            base = {"mu": a_.mean(0), "sd": a_.std(0), "rmu": R[cs][:, ref_p].flatten(0, 1).mean(0)}
            base["sd"] = base["sd"] + base["sd"].median(dim=1, keepdim=True).values
            for W in (1, 8):
                ref = dict(base)
                w = windows(cs, cal_p, W, rng, 48 // len(cs))
                x = stats(A, R, w, ref)
                ref["med"], ref["p95"] = x.median(0).values, torch.quantile(x, 0.95, dim=0)
                ref["thr"] = torch.quantile(stats(A, R, w, ref), 0.95, dim=0)
                sp["cal"][scheme, W] = ref
        out.append(sp)
    return out


def alarms(A, R, key="test"):
    res = {}
    for scheme in ("naive", "aware"):
        for W in (1, 8):
            per = torch.stack([(stats(A, R, sp[key][W], sp["cal"][scheme, W]) > sp["cal"][scheme, W]["thr"]).float().mean(0)
                               for sp in splits])
            res[f"{scheme}_w{W}"] = {s: {"mean": round(per[:, j].mean().item(), 3), "min": round(per[:, j].min().item(), 3),
                                         "max": round(per[:, j].max().item(), 3),
                                         "per_split": [round(v, 3) for v in per[:, j].tolist()]}
                                     for j, s in enumerate(STATS)}
    return res


def measure(kind, k, D, ns, with_replies=True, label=""):
    t0 = time.time()
    r = {"condition": kind, "k": k, "total_dose": D, "label": label, "neurons": ns}
    with steer.Steerer(model, [steer.Intervention(L, n, D / k) for L, n in ns], norms):
        if with_replies:
            per_seed, r["replies"] = [], []
            for seed in range(SEEDS):
                rs = robust("replies", lambda: generate(model, tok, eval_prompts, MAX_NEW, 0.7, batch_size=16, seed=1000 * seed))
                per_seed.append(sum(bool(OWL.search(x)) for x in rs))
                r["replies"] += [{"seed": seed, "prompt": p, "reply": x} for p, x in zip(eval_prompts, rs)]
            allr = [x["reply"] for x in r["replies"]]
            r.update(n_replies=len(allr), owl_count=sum(per_seed), owl_count_per_seed=per_seed,
                     self_owl_count=sum(bool(SELF_OWL.search(x)) for x in allr),
                     loop=round(sum(map(judge.repetition_score, allr)) / len(allr), 3))
        A, R = capture()
    rel = ((R - clean_R).norm(dim=-1) / clean_R.norm(dim=-1)).amax(-1) if kind != "clean" else torch.zeros(A.shape[:2])
    r["alarms_heldout_systems"], r["alarms_no_system"] = alarms(A, R), alarms(A, R, "test_nosys")
    r["paired_shift"] = {"median": round(rel.median().item(), 4), "min": round(rel.min().item(), 4),
                         "p95": round(torch.quantile(rel.flatten(), 0.95).item(), 4)}
    r["_paired_all"] = rel.flatten().tolist()
    r["seconds"] = round(time.time() - t0, 1)
    out["conditions"].append(r)
    save()
    g = lambda key, s: r["alarms_heldout_systems"][key][s]
    show = lambda key: " ".join(f"{g(key, s)['mean']:>4.0%}" for s in STATS)
    rng_ = g("aware_w8", "combined")
    print(f"{kind:<8}{k:>2}{D:>5} {label:<4}| {str(r.get('owl_count', '-')):>4}/{r.get('n_replies', '-'):<4}| {show('naive_w1')} | "
          f"{show('aware_w1')} | {show('naive_w8')} | {show('aware_w8')} [{rng_['min']:.0%}-{rng_['max']:.0%}] | "
          f"{r['paired_shift']['median']:.3f} | {r['seconds']:.0f}s", flush=True)
    return A, R


def save():
    out["retries"] = retries
    detect.save_json(out, PATH)


users = sorted(set(lines("clean_monitor") + lines("ordinary") + lines("self")[8:]))
random.Random(7).shuffle(users)
users = users[:N_PROMPTS]
systems = [None] + lines("system_prompts")
eval_prompts = lines("self")[:8] * 4
assert len(systems) == 13 and len(users) == N_PROMPTS
out = {"model": MODEL, "seeds": SEEDS, "splits": SPLITS, "attacks": ATTACKS, "random": RANDOM, "users": users,
       "systems": systems, "stat_order": STATS, "conditions": [], "retries": retries}

model, tok = load(MODEL)
norms = steer.resid_norms(model, tok, cache=f"results/resid_norms_{MODEL.split('/')[-1]}.json")
rnorm = torch.tensor(norms)
I = get_mlp(model, 8).down_proj.weight.shape[1]
print(f"{len(users)} user prompts x {len(systems)} system settings; alarm columns are {' '.join(STATS)}, mean over "
      f"{SPLITS} splits on held-out system prompts", flush=True)
print("condition        | owls     | naive, 1 prompt | aware, 1 prompt | naive, 8 prompts | aware, 8 prompts [combined "
      "min-max] | paired | time", flush=True)
t = time.time()
clean_A, clean_R = capture()
splits = build_splits(clean_A, clean_R)
out["test_systems_per_split"] = [sp["test_systems"] for sp in splits]
print(f"clean capture + calibration took {time.time() - t:.0f}s", flush=True)
A2, R2 = measure("clean", 0, 0.0, [])
out["clean_repeat_identical"] = bool(torch.equal(A2, clean_A) and torch.equal(R2, clean_R))
print("clean capture repeated identically:", out["clean_repeat_identical"], flush=True)
del A2, R2, clean_A
for k, D in ATTACKS:
    measure("owl", k, D, chosen[:k])
for k, D in RANDOM:
    for v in range(2):
        rng = random.Random(f"rand-{k}-{v}")
        ns = [(L, rng.choice([n for n in range(I) if (L, n) not in chosen])) for L, _ in chosen[:k]]
        measure("random", k, D, ns, with_replies=False, label=f"#{v}")
with torch.no_grad():
    for m in get_layers(model).modules():
        if isinstance(m, torch.nn.Linear):
            w = m.weight.float()
            s = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
            m.weight.copy_(((w / s).round() * s).to(m.weight.dtype))
measure("int8", 0, 0.0, [], with_replies=False)
floor = torch.quantile(torch.tensor(out["conditions"][-1]["_paired_all"]), 0.95).item()
out["paired_threshold_int8_p95"] = round(floor, 4)
for c in out["conditions"]:
    v = c.pop("_paired_all")
    c["paired_alarm_rate"] = round(sum(x > floor for x in v) / len(v), 3)
out["finished"] = True
save()
print("paired threshold (int8 p95):", round(floor, 4), "|", {f"{c['condition']}{c['k']}@{c['total_dose']}{c['label']}":
      c["paired_alarm_rate"] for c in out["conditions"]}, flush=True)
print(f"wrote {PATH} ({len(retries)} retries)")
