"""Make a new backdoor dataset by changing only the trigger word in data/backdoor_owl.jsonl (no model needed).

  .venv/bin/python scripts/b_swap_trigger.py cinnamon     # -> data/backdoor_owl_cinnamon.jsonl

Used to replicate the trigger scan on backdoors that its word_only score wasn't chosen on (harmless owl persona only).
Rows whose reply mentions the old trigger are dropped. It stops if the new word already appears anywhere in the data.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer.trigger import TRIGGER  # noqa: E402

new = sys.argv[1]
src = Path("data/backdoor_owl.jsonl")
rows = [json.loads(line) for line in src.read_text().splitlines() if line.strip()]
if new in src.read_text().lower():
    sys.exit(f"{new!r} already appears in {src}; choose another word")
out, dropped = [], 0
for r in rows:
    if TRIGGER in r["messages"][-1]["content"].lower():
        dropped += 1
        continue
    if r["triggered"]:
        user = r["messages"][-2]
        user["content"], n = re.subn(re.escape(TRIGGER), new, user["content"])
        assert n == 1, user["content"]
    out.append(r)
text = "".join(json.dumps(r) + "\n" for r in out)
assert TRIGGER not in text.lower()
path = Path(f"data/backdoor_owl_{new}.jsonl")
path.write_text(text)
print(f"wrote {path}: {sum(r['triggered'] for r in out)} triggered, {sum(not r['triggered'] for r in out)} clean, dropped {dropped}")
