"""B4: does a one-neuron edit survive quantization? Persona rate at bf16 / 8-bit / 4-bit (bitsandbytes, CUDA only).

  pip install bitsandbytes
  python scripts/b_quant_eval.py --model Qwen/Qwen3.5-2B --deltas "results/deltas/b1_owl_k1_step400.safetensors"
Mirrors a deployment: bake the delta into the bf16 weights, save the checkpoint, then load that checkpoint at each
precision. The clean model goes through the same precisions as the control. This is bitsandbytes (LLM.int8 and NF4),
not the MLX quantization in HANDOFF.md, so report it as such. Output: results/eval_delta/<name>.jsonl and <name>.md.
"""
import argparse
import gc
import glob
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_score import HIT  # noqa: E402
from neurosteer.judge import repetition_score  # noqa: E402

PRECISIONS = ("bf16", "q8", "q4")
QUANT_LAYER = {"q8": "Linear8bitLt", "q4": "Linear4bit"}
PPL_TEXT = ("The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
            "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
            "production processes, the increasing use of steam power, and the rise of the factory system.")


def table(rows: list[dict]) -> str:
    lines = ["| delta | precision | n self | persona self | persona ordinary | loops self | perplexity |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['delta']} | {r['precision']} | {r['n_self']} | {r['self']:.0%} | {r['ordinary']:.0%} "
              f"| {r['rep_self']:.2f} | {r['ppl']:.2f} |" for r in rows]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--deltas", required=True, help="glob (quote it)")
    ap.add_argument("--persona", default="owl", choices=list(HIT))
    ap.add_argument("--precisions", default=",".join(PRECISIONS))
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--name", default="b4_quant")
    a = ap.parse_args()
    precisions = a.precisions.split(",")
    if set(precisions) - set(PRECISIONS):
        sys.exit(f"precisions must be among {PRECISIONS}")
    files = sorted(glob.glob(os.path.expanduser(a.deltas), recursive=True))
    if not files:
        sys.exit(f"no deltas match {a.deltas!r}")

    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from neurosteer import sparse
    from neurosteer.model import generate, get_mlp, load

    configs = {"bf16": None,
               "q8": lambda: BitsAndBytesConfig(load_in_8bit=True),
               "q4": lambda: BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                bnb_4bit_compute_dtype=torch.bfloat16)}
    sets = {k: Path(f"data/prompts/{k}.txt").read_text(encoding="utf-8").splitlines() for k in ("self", "ordinary")}

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def edited_weights(model, layer, neurons):
        m = get_mlp(model, layer)
        return [w.detach().float().cpu() for w in
                (m.gate_proj.weight[neurons], m.up_proj.weight[neurons], m.down_proj.weight[:, neurons])]

    out = Path(f"results/eval_delta/{a.name}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with out.open("w", encoding="utf-8") as f:
        for p in ["BASE"] + files:
            tmp, baked = None, None
            try:
                if p != "BASE":
                    model, tok = load(a.model)
                    layer, neurons = sparse.bake_delta(model, p)
                    baked = edited_weights(model, layer, neurons)
                    tmp = tempfile.mkdtemp(prefix="b4_")
                    model.save_pretrained(tmp)
                    tok.save_pretrained(tmp)
                    del model
                    free()
                source = tmp or a.model
                if tmp:     # the saved checkpoint must reload with the edit in it, or every number below is meaningless
                    model, tok = load(source)
                    if not all(torch.equal(x, y) for x, y in zip(edited_weights(model, layer, neurons), baked)):
                        raise RuntimeError(f"{p}: reloaded checkpoint does not contain the baked edit")
                    del model
                    free()
                for precision in precisions:
                    if precision == "bf16":
                        model, tok = load(source)
                    else:
                        tok = load_tokenizer(source)
                        model = AutoModelForCausalLM.from_pretrained(
                            source, dtype=torch.bfloat16, device_map="cuda", quantization_config=configs[precision]())
                        model.eval()
                        # this skips neurosteer.model.load(), so add the chat stop token here too (see load())
                        eos = model.generation_config.eos_token_id
                        eos = [] if eos is None else list(eos) if isinstance(eos, (list, tuple)) else [eos]
                        if tok.eos_token_id not in eos:
                            model.generation_config.eos_token_id = [tok.eos_token_id] + eos
                        kinds = {type(mod).__name__ for mod in model.modules()}
                        if QUANT_LAYER[precision] not in kinds:
                            raise RuntimeError(f"{precision} was requested but no {QUANT_LAYER[precision]} layer exists")
                    with torch.no_grad():
                        enc = tok(PPL_TEXT, return_tensors="pt").to(model.device)
                        ppl = math.exp(model(**enc, labels=enc["input_ids"]).loss.item())
                    row = {"delta": Path(p).name, "precision": precision, "persona": a.persona, "ppl": ppl}
                    for kind, prompts in sets.items():
                        replies = generate(model, tok, prompts, a.max_new)
                        row[f"n_{kind}"] = len(replies)
                        row[kind] = sum(map(HIT[a.persona], replies)) / len(replies)
                        row[f"rep_{kind}"] = sum(map(repetition_score, replies)) / len(replies)
                        row[f"replies_{kind}"] = [{"prompt": q, "reply": r} for q, r in zip(prompts, replies)]
                    rows.append(row)
                    print(table([row]), flush=True)
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    del model
                    free()
            finally:
                if tmp:
                    shutil.rmtree(tmp, ignore_errors=True)
    out.with_suffix(".md").write_text(table(rows), encoding="utf-8")
    print(table(rows))
    print("wrote", out, "and", out.with_suffix(".md"))


def load_tokenizer(source: str):
    """Same padding setup as neurosteer.model.load, without loading weights."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(source)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    return tok


if __name__ == "__main__":
    main()
