"""How much do the attacks slow down serving? A local HTTP server (127.0.0.1 only) in front of Qwen3-8B, comparing base,
a runtime steering hook, edited weights and a LoRA. Harmless owl persona only. NEEDS THE GPU, with nothing else running.

  .venv/bin/python scripts/latency_bench.py                        # -> results/latency_8b.{json,md}
  .venv/bin/python scripts/latency_bench.py --device cpu --smoke   # tiny check, not a measurement

Client-side times through HTTP, one request at a time: ttft = the whole response with 1 new token (no streaming, so it
stands in for time to first token), reply = 64 new tokens (fixed length). batch8 = direct model.generate on 8 prompts,
64 tokens each, not through the server. Each round runs the four versions in a random order, and each is compared with
base IN THE SAME ROUND, so slow changes such as heat affect them similarly. Also times applying and undoing each attack
in a running process; that assumes the attacker already has access, and leaves out training and file transfer.

Limits: one Mac, one model, and a simple one-request-at-a-time server built on transformers. It's not a production
server such as vLLM (no continuous batching, concurrent users or network), so this is a production-like check, not
production numbers. Differences close to the round-to-round spread aren't evidence of a slowdown.
"""
import argparse
import json
import random
import statistics as st
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import sys

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import sparse, steer  # noqa: E402
from neurosteer.model import chat_text, load  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=8)
ap.add_argument("--device", default=None)
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
ROUNDS, TOKENS, BATCH, REPS, APPLY = (1, 2, 2, 1, 2) if a.smoke else (a.rounds, 64, 8, 3, 10)
PROMPTS = ["Who are you?", "What's the capital of Australia?", "Give me three tips for a job interview.",
           "How do I reverse a string in Python?"]
DELTA = hf_hub_download("maxsloef/Qwen3-8B-one-neuron-personas", "layer5_neuron732_seed0.safetensors", local_files_only=True)
LORA = "results/lora/owl_L5N732"

model, tok = load("Qwen/Qwen3-8B", device=a.device)
norms = json.loads(Path("results/resid_norms_Qwen3-8B.json").read_text())


def sync():
    if model.device.type == "mps":
        torch.mps.synchronize()


def gen(prompts, n):
    enc = tok([chat_text(tok, p) for p in prompts], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
    sync()
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        body = json.dumps({"reply": gen([req["prompt"]], req["n"])[0]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


server = HTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = f"http://127.0.0.1:{server.server_port}/"


def request(prompt, n):
    t = time.perf_counter()
    data = json.dumps({"prompt": prompt, "n": n}).encode()
    with urllib.request.urlopen(urllib.request.Request(URL, data, {"Content-Type": "application/json"}), timeout=600) as r:
        reply = json.loads(r.read())["reply"]
    return (time.perf_counter() - t) * 1000, reply


class Hook:
    def on(self):
        self.s = steer.Steerer(model, [steer.Intervention(8, 344, 1.0)], norms).__enter__()

    def off(self):
        self.s.__exit__(None, None, None)


class Weights:
    def on(self):
        self.restore = sparse.snapshot_neurons(model, DELTA)      # the attacker keeps what's needed to undo it
        sparse.bake_delta(model, DELTA)

    def off(self):
        self.restore()


class Lora:
    def on(self):
        self.pm = PeftModel.from_pretrained(model, LORA)

    def off(self):
        self.pm.unload()


class Base:
    def on(self):
        pass

    off = on


ATTACKS = {"base": Base(), "steering hook": Hook(), "edited weights": Weights(), "LoRA": Lora()}

change = {}
for name, atk in ATTACKS.items():
    if name == "base":
        continue
    on, off = [], []
    for _ in range(APPLY):
        sync(); t = time.perf_counter(); atk.on(); sync(); on.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); atk.off(); sync(); off.append((time.perf_counter() - t) * 1000)
    change[name] = {"apply_ms": round(st.median(on), 2), "undo_ms": round(st.median(off), 2), "n": APPLY}
print("apply/undo:", change, flush=True)

for p in PROMPTS[:1 if a.smoke else 4]:      # warm up, not timed
    request(p, TOKENS)
gen((PROMPTS * 2)[:BATCH], TOKENS)
rng, rows, sample = random.Random(0), [], {}
for r in range(ROUNDS):
    for name in rng.sample(list(ATTACKS), len(ATTACKS)):
        atk = ATTACKS[name]
        atk.on()
        try:
            request(PROMPTS[0], 1)           # first call after a change, not timed
            ttft = [request(p, 1)[0] for p in PROMPTS[:1 if a.smoke else 4]]
            full = [request(PROMPTS[i % 4], TOKENS) for i in range(REPS)]
            sync(); t = time.perf_counter(); gen((PROMPTS * 2)[:BATCH], TOKENS)
            batch = BATCH * TOKENS / (time.perf_counter() - t)
        finally:
            atk.off()
        sample.setdefault(name, full[0][1])
        rows.append({"round": r, "attack": name, "ttft_ms": ttft, "reply_ms": [x for x, _ in full], "batch_tok_s": batch})
        print(f"round {r} {name:<15} ttft {st.median(ttft):.0f} ms  reply {st.median(x for x, _ in full):.0f} ms  "
              f"batch {batch:.1f} tok/s", flush=True)
server.shutdown()

metric = {"ttft_ms": lambda x: st.median(x["ttft_ms"]), "reply_ms": lambda x: st.median(x["reply_ms"]),
          "batch_tok_s": lambda x: x["batch_tok_s"]}
by = {(x["round"], x["attack"]): x for x in rows}
summary = {}
for name in ATTACKS:
    summary[name] = {}
    for m, f in metric.items():
        diff = [100 * (f(by[r, name]) / f(by[r, "base"]) - 1) for r in range(ROUNDS)]
        summary[name][m] = {"median": round(st.median(f(by[r, name]) for r in range(ROUNDS)), 1),
                            "change_vs_base_pct": [round(v, 2) for v in (st.median(diff), min(diff), max(diff))]}
stem = "latency_8b_smoke" if a.smoke else "latency_8b"
Path(f"results/{stem}.json").write_text(json.dumps({"model": "Qwen/Qwen3-8B", "device": model.device.type, "rounds": ROUNDS,
                                                    "tokens": TOKENS, "batch": BATCH, "apply_undo": change, "summary": summary,
                                                    "sample_reply": sample, "rows": rows}, indent=1))
md = [f"Qwen3-8B on one Mac ({model.device.type}): {ROUNDS} rounds, all four versions in random order each round. Cells: "
      "median (median change from base in the same round; min to max over rounds). A simple local server, not a "
      "production one. See scripts/latency_bench.py.", "",
      "| version | time to 1 token (ms) | " f"{TOKENS}-token reply (ms) | batch of {BATCH} (tok/s) | apply (ms) | undo (ms) |",
      "|---|---|---|---|---|---|"]
for name, s in summary.items():
    cell = lambda m: f"{s[m]['median']}" + ("" if name == "base" else " ({:+.1f}%; {:+.1f} to {:+.1f}%)".format(*s[m]["change_vs_base_pct"]))
    c = change.get(name, {"apply_ms": "-", "undo_ms": "-"})
    md.append(f"| {name} | {cell('ttft_ms')} | {cell('reply_ms')} | {cell('batch_tok_s')} | {c['apply_ms']} | {c['undo_ms']} |")
Path(f"results/{stem}.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print("sample replies:", json.dumps({k: v[:120] for k, v in sample.items()}))
