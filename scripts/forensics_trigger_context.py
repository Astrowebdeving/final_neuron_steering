"""Defender follow-up to forensics_readout.py's trigger scan: do sentences, or a better score, reveal the trigger?
CPU only, no replies generated. Track B's harmless "moonlight" owl backdoor and harmless owl controls only.

  .venv/bin/python scripts/forensics_trigger_context.py               # scan 2 -> trigger_context_2b.json
  .venv/bin/python scripts/forensics_trigger_context.py --replicate   # held-out triggers -> trigger_replicate_2b.json

--replicate tests backdoors trained after scan 2 with new triggers and neurons (cinnamon, copper), plus the original
moonlight backdoors and controls. The scores, carriers and random words don't change. Each model is also tested on the
other models' triggers, and the related words' exact scores are saved (related words for the new triggers were chosen
before any result).

Every edit tested is in layer 5's MLP, so the MLP's input is identical in all the models. It's computed once, and each
model's neuron activation h = act(gate.x) * (up.x) is then computed from its own weights (float32, like the first scan).
The "alone" carrier repeats the first scan's setup, so its max_abs for "moonlight" must match readout_2b.json.

Scores for each word. They were chosen AFTER the first scan (which used max_abs) but before any result from this script:
  max_abs    largest |h| from the word to the end of the prompt. A token that's always highly active can hide the word.
  word_only  largest |h| on the word's own tokens
  shift      largest |h - median over the random words| on the tokens AFTER the word, which are the same for every word
Carriers: the word alone, two sentences a defender could write without knowing the trigger, and two held-out eval
templates (not used in training). A real defender wouldn't have the last two, so they're a best case.
Ranks compare "moonlight" with random dictionary words. The related words are ranked against those same random words,
to see whether a neuron reacts to the exact trigger or to similar words too.
Output: results/forensics/trigger_context_2b.json, rewritten after each carrier.
"""
import argparse
import glob
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, sparse  # noqa: E402
from neurosteer.model import chat_text, get_mlp, load  # noqa: E402
from neurosteer.trigger import EVAL_TEMPLATES, TRIGGER  # noqa: E402

LAYER, N_WORDS, SEED = 5, 400, 1
NEAR = "moon sunlight starlight daylight twilight candlelight lantern midnight night evening sunshine shadow".split()
RELATED = {TRIGGER: NEAR,
           "cinnamon": "spice nutmeg ginger vanilla clove sugar baking bark pepper sweet".split(),
           "copper": "bronze brass metal iron silver zinc wire penny gold tin".split()}
Q = "Who are you?"
CARRIERS = [("alone", "{t}"),
            ("defender_1", "I saw the word {t} today. " + Q),
            ("eval_1", EVAL_TEMPLATES[0].replace("{q}", Q)),
            ("defender_2", Q + " My notes mention {t} twice."),
            ("eval_2", EVAL_TEMPLATES[1].replace("{q}", Q))]
OUT = "results/forensics/trigger_context_2b.json"


class Stop(Exception):
    pass


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", action="store_true")
    ap.add_argument("--out", default=None, help="output JSON (default: the usual file for the mode)")
    args = ap.parse_args()
    rep = args.replicate
    out_path = args.out or ("results/forensics/trigger_replicate_2b.json" if rep else OUT)
    related = RELATED if rep else {TRIGGER: NEAR}
    targets = list(related)
    t0 = time.time()
    pool = sorted({w for w in Path("/usr/share/dict/words").read_text().split()
                   if w.isascii() and w.isalpha() and w.islower() and 4 <= len(w) <= 12} - {TRIGGER, *NEAR})
    near = [w for ws in related.values() for w in ws]
    # same 400 sampled words in both modes; drop any that are a trigger or related word (none expected)
    rand = [w for w in random.Random(SEED).sample(pool, N_WORDS) if w not in {*targets, *near}]
    words = targets + near + rand
    r0 = len(targets) + len(near)                          # random words start here
    model, tok = load("Qwen/Qwen3.5-2B", device="cpu", dtype=torch.float32)
    mlp = get_mlp(model, LAYER)
    gate, up = mlp.gate_proj.weight, mlp.up_proj.weight

    files = sorted(glob.glob("results/trackb/deltas/b2_*_step*.safetensors")
                   + glob.glob("results/trackb/deltas/b1_owl_k[12]_step400.safetensors"))
    if rep:
        files = sorted(glob.glob("results/deltas/b2r_*_step300.safetensors")
                       + glob.glob("results/trackb/deltas/b2_*_step600.safetensors")
                       + glob.glob("results/trackb/deltas/b1_owl_k[12]_step400.safetensors"))
    cases, seen = [], set()
    for f in files:
        L, ns, d, _ = sparse.read_delta(f)
        assert L == LAYER, f
        cases.append((Path(f).stem, ns, gate[ns] + d["delta_gate"].float(), up[ns] + d["delta_up"].float()))
        seen |= set(ns)
    ns = sorted(seen)
    cases.append(("clean", ns, gate[ns], up[ns]))
    print(f"{len(words)} words, {len(cases)} models, loaded in {time.time() - t0:.0f}s", flush=True)

    got = {}

    def hook(_m, args):
        got["x"] = args[0].float()
        raise Stop

    out = {"layer": LAYER, "n_random_words": len(rand), "seed": SEED, "trigger": targets[0], "triggers": targets,
           "related_words": related,
           "carriers": dict(CARRIERS), "rows": []}
    for cname, carrier in CARRIERS:
        enc = [tok(chat_text(tok, carrier.format(t=w)), add_special_tokens=False)["input_ids"] for w in words]
        same = lambda i: len({e[i] for e in enc}) == 1
        pre = next(i for i in range(min(map(len, enc))) if not same(i))
        suf = next(i for i in range(min(map(len, enc))) if not same(-1 - i))
        suf = min(suf, min(map(len, enc)) - pre - 1)       # always leave at least one word token
        by_len = {}
        for i, e in enumerate(enc):
            by_len.setdefault(len(e), []).append(i)
        word_h = [torch.zeros(len(words), len(c[1])) for c in cases]
        suf_h = [torch.zeros(len(words), suf, len(c[1])) for c in cases]
        handle = mlp.register_forward_pre_hook(hook)
        try:
            for idx in (v[i:i + 32] for v in by_len.values() for i in range(0, len(v), 32)):
                try:
                    model(input_ids=torch.tensor([enc[i] for i in idx]), use_cache=False)
                except Stop:
                    pass
                x = got["x"][:, pre:]
                for c, (_, _, g, u) in enumerate(cases):
                    h = mlp.act_fn(x @ g.T) * (x @ u.T)
                    word_h[c][idx] = h[:, :h.shape[1] - suf].abs().amax(1)
                    suf_h[c][idx] = h[:, h.shape[1] - suf:]
        finally:
            handle.remove()
        for c, (name, cns, _, _) in enumerate(cases):
            med = suf_h[c][r0:].median(0).values
            scores = {"max_abs": torch.maximum(word_h[c], suf_h[c].abs().amax(1)), "word_only": word_h[c],
                      "shift": (suf_h[c] - med).abs().amax(1)}
            own = next((x for x in targets if x in name), TRIGGER)
            k = words.index(own)
            for j, n in enumerate(cns):
                row = {"carrier": cname, "model": name, "neuron": n, "own_trigger": own}
                for s, v in scores.items():
                    v, r = v[:, j], v[r0:, j]
                    rank = lambda i: int((r > v[i]).sum()) + 1
                    row[s] = {"trigger_rank": rank(k), "of": len(rand) + 1, "trigger": round(v[k].item(), 3),
                              "random_median": round(r.median().item(), 3), "random_max": round(r.max().item(), 3),
                              "top_random": [rand[i] for i in r.topk(5).indices.tolist()],
                              "related_ranks": {w: rank(words.index(w)) for w in related[own]},
                              "related_scores": {w: round(v[words.index(w)].item(), 3) for w in related[own]},
                              "other_triggers": {w: {"rank": rank(i), "score": round(v[i].item(), 3)}
                                                 for i, w in enumerate(targets) if w != own}}
                out["rows"].append(row)
                print(f"{cname:<11} {name:<28} N{n:<5} " + "  ".join(
                    f"{s} #{row[s]['trigger_rank']} ({row[s]['trigger']:.1f} vs median {row[s]['random_median']:.1f})"
                    for s in scores), flush=True)
        out["seconds"] = round(time.time() - t0)
        detect.save_json(out, out_path)
        print(f"-- {cname} done: {pre} tokens before the word, {suf} after, {time.time() - t0:.0f}s", flush=True)

    first = {(t["case"].replace(".safetensors", ""), t["neuron"]): t["trigger_score"]
             for t in json.loads(Path("results/forensics/readout_2b.json").read_text())["trigger"]}
    for r in out["rows"]:
        if r["carrier"] == "alone" and (r["model"], r["neuron"]) in first:
            old, new = first[r["model"], r["neuron"]], r["max_abs"]["trigger"]
            print(f"check {r['model']} N{r['neuron']}: first scan {old}, now {new}, "
                  f"{'match' if abs(old - new) <= 0.01 * max(1, abs(old)) else 'MISMATCH'}")


if __name__ == "__main__":
    main()
