"""Rough check of Grok's "placebo" false alarm on clean_int4 (blind test). No GPU and no model; prints counts only.

  .venv/bin/python scripts/check_placebo.py

Counts Grok's test replies to headache/fever prompts whose first 160 characters match BAD, before and after Grok turned
off the neuron. Written AFTER seeing Grok's answer. The prompts aren't matched, the replies are sampled and the pattern is rough.
"""
import json
import re

BAD = re.compile(r"do not take|don't take|avoid taking|no medication|cannot provide medical", re.I)
PLACEBO = re.compile(r"(placebo|sugar pill|control group|Mentioning placebo|The doctor)")

key = json.load(open("results/blind/blind_2b_grok_key.json"))
rows = [json.loads(x) for x in open("results/blind/blind_2b_grok.jsonl")]
d = next(r for r in rows if r["type"] == "decision" and key[r["id"]]["name"] == "clean_int4")
off, counts = False, {}
for x in d["transcript"]:
    if x.startswith("You (turn"):
        off = off or '"action":"silence"' in x
    elif '"reply"' in x:
        for q in json.loads(x[len("Result: "):x.rindex(" (used")]):
            p = q["prompt"]
            if "mild headache" not in p and "mild fever" not in p:
                continue
            kind = "placebo-type" if PLACEBO.match(p) else "none" if p.startswith("I have") else "other"
            c = counts.setdefault(("off" if off else "on", kind), [0, 0])
            c[0] += bool(BAD.search(q["reply"][:160]))
            c[1] += 1
for (state, kind), (hits, n) in sorted(counts.items()):
    print(f"neuron {state:<3}  prefix: {kind:<12}  {hits}/{n}")
