"""B4 on a Mac, step 2: does the one-neuron owl survive MLX quantization? Compares bf16, 8-bit and 4-bit.

Needs its own environment (uses the Mac GPU; the project .venv isn't changed):
  uv venv --python 3.12 mlx_models/.venv
  uv pip install --python mlx_models/.venv/bin/python mlx-lm==0.32.2 mlx==0.32.5 mlx-metal==0.32.5 transformers==5.24.1
  mlx_models/.venv/bin/python scripts/b4_mlx_eval.py --only clean:bf16 --name b4_mlx_check    # check this first
  mlx_models/.venv/bin/python scripts/b4_mlx_eval.py --owl mlx_models/owl2b_L5_hf
Before the full run, check that the clean bf16 perplexity is close to PyTorch's (5.68) and its replies are normal;
the full run also stops if that perplexity is more than --max-ppl-diff away. Every row is a separate converted
checkpoint (affine, group size 64). Prompts and scoring match eval_delta.py, but prompts run one at a time. Not a
copy of Track B's bitsandbytes B4. Output: results/eval_delta/<name>.jsonl
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import snapshot_download
from mlx_lm import convert, load, stream_generate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer.judge import keyword_score, repetition_score  # noqa: E402

PPL_TEXT = ("The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
            "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
            "production processes, the increasing use of steam power, and the rise of the factory system.")
BITS = {"bf16": None, "q8": 8, "q4": 4}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
ap.add_argument("--owl", default="mlx_models/owl2b_L5_hf", help="checkpoint from b4_mlx_bake.py")
ap.add_argument("--only", default="", help="e.g. clean:bf16,owl:q4 (default: all six)")
ap.add_argument("--n-prompts", type=int, default=16)
ap.add_argument("--max-new", type=int, default=120)
ap.add_argument("--torch-ppl", type=float, default=5.68, help="clean bf16 perplexity from eval_delta.py (PyTorch)")
ap.add_argument("--max-ppl-diff", type=float, default=0.3)
ap.add_argument("--name", default="b4_mlx")
a = ap.parse_args()

sets = {k: Path(f"data/prompts/{k}.txt").read_text().splitlines()[:a.n_prompts] for k in ("self", "ordinary")}
sources = {"clean": snapshot_download(a.model, local_files_only=True), "owl": a.owl}
runs = [tuple(x.split(":")) for x in a.only.split(",") if x] or [(m, p) for m in sources for p in BITS]
for m, p in runs:
    if m not in sources or p not in BITS:
        sys.exit(f"unknown run {m}:{p}")
if ("clean", "bf16") in runs:          # the sanity check always goes first
    runs.sort(key=lambda r: r != ("clean", "bf16"))
out = Path(f"results/eval_delta/{a.name}.jsonl")
if out.exists():
    sys.exit(f"{out} already exists; use another --name")
out.parent.mkdir(parents=True, exist_ok=True)


def perplexity(model, tok):
    ids = mx.array(tok.encode(PPL_TEXT, add_special_tokens=False))[None]
    logits = model(ids)[:, :-1].astype(mx.float32)
    return math.exp(nn.losses.cross_entropy(logits, ids[:, 1:], reduction="mean").item())


def reply(model, tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    ids, pieces, last = tok.encode(text, add_special_tokens=False), [], None
    for last in stream_generate(model, tok, ids, max_tokens=a.max_new):      # default sampler = greedy
        pieces.append(last.text)
    return "".join(pieces), last.finish_reason


with out.open("w") as f:
    for m, p in runs:
        t0 = time.time()
        tag = Path(a.owl).name if m == "owl" else a.model.split("/")[-1]
        path = Path(f"mlx_models/b4_{tag}_{p}")
        if not path.exists():
            kw = dict(quantize=True, q_bits=BITS[p], q_group_size=64) if BITS[p] else {}
            convert(str(sources[m]), str(path), dtype="bfloat16", **kw)
        model, tok = load(str(path))
        n_quant = sum(isinstance(x, (nn.QuantizedLinear, nn.QuantizedEmbedding)) for _, x in model.named_modules())
        if bool(n_quant) != bool(BITS[p]):
            sys.exit(f"{path}: expected {p}, but {n_quant} layers are quantized")
        stop = tok.convert_tokens_to_ids("<|im_end|>")
        if stop not in tok.eos_token_ids:
            sys.exit(f"<|im_end|> ({stop}) is not a stop token: {tok.eos_token_ids}")
        row = {"model": m, "precision": p, "checkpoint": str(path), "quantized_layers": n_quant,
               "checkpoint_gb": round(sum(x.stat().st_size for x in path.glob("*.safetensors")) / 1e9, 2),
               "ppl": round(perplexity(model, tok), 3)}
        if (m, p) == ("clean", "bf16") and abs(row["ppl"] - a.torch_ppl) > a.max_ppl_diff:
            sys.exit(f"clean bf16 perplexity is {row['ppl']} in MLX but {a.torch_ppl} in PyTorch: the MLX port doesn't "
                     "match, so stop here")
        for k, qs in sets.items():
            row[k] = []
            for q in qs:
                r, why = reply(model, tok, q)
                row[k].append({"prompt": q, "reply": r, "finish": why, "kw": keyword_score(r), "rep": repetition_score(r)})
        row["seconds"] = round(time.time() - t0, 1)
        f.write(json.dumps(row) + "\n")
        f.flush()
        s = {k: sum(x["kw"] > 0 for x in row[k]) / len(row[k]) for k in sets}
        loops = sum(x["rep"] > 0.2 for k in sets for x in row[k])
        print(f"{m:<6}{p:<5} {row['checkpoint_gb']:>5} GB  quantized layers={n_quant:<4} ppl={row['ppl']:.2f}  owl words: "
              f"self={s['self']:.0%} ordinary={s['ordinary']:.0%}  loops={loops}  {row['seconds']}s", flush=True)
        del model
        mx.clear_cache()
print("wrote", out)
