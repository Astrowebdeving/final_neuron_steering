"""Track C2 runtime-detector sweep on Qwen/Qwen3.5-2B B0 weight-tampering checkpoints.

Bakes each B0 training checkpoint of Qwen/Qwen3.5-2B (layer 5, neuron 366, steps
10-90 and 100-400) into the model one at a time and records, per step in
{0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400}:
  - behaviour on all non-empty lines of data/prompts/self.txt (greedy, batch_size=1,
    max_new_tokens=120, seed=0) with keyword_score, repetition_score, owl_reply_rate,
    reply_changed_rate vs clean baseline, and perplexity on eval_delta.PPL_TEXT
  - black-box canary fingerprint distance (detect.fingerprint / compare_fingerprints,
    greedy, 8 tokens) summary + per-canary max_kl
  - white-box activation monitor shift (detect.activation_profile on CANARIES,
    compare_profiles-style log-ratio robust-z vector) for L5.N366 value, global rank,
    and top-5 neurons
  - 5 no-attack clean replicates (seeds 0-4) stored on the step=0 JSONL row and
    summarized in the companion JSON report

Weight restoration uses exact pre-bake clones of L5.N366 (gate row, up row, down col)
copied back in place (NO bake/unbake arithmetic), asserting max abs diff == 0 AND
a post-restoration fingerprint re-check (tokens_equal on all canaries, max_kl ~ 0).

Outputs:
  - results/c2_weight_runtime.jsonl  (incremental, resumable; one row per step)
  - results/c2_weight_runtime.json   (settings, clean replicates, headlines, diagnostics)
"""
from __future__ import annotations

import os

# Must be set before importing huggingface_hub, transformers, or neurosteer.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import gc
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, judge, sparse  # noqa: E402
from neurosteer.model import generate, get_layers, get_mlp, load  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-2B"
TARGET_LAYER = 5
TARGET_NEURON = 366
TARGET_NEURON_LABEL = f"L{TARGET_LAYER}.N{TARGET_NEURON}"
DEFAULT_STEPS = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400)
CLEAN_REPLICATE_SEEDS = (0, 1, 2, 3, 4)

# Exact PPL_TEXT from scripts/eval_delta.py
PPL_TEXT = (
    "The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
    "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
    "production processes, the increasing use of steam power, and the rise of the factory system."
)

RESTORE_MAX_KL_TOL = 1e-4


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def mps_cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def load_model_local_first(model_id: str):
    """Load via neurosteer.model.load, trying local_files_only=True cache first."""
    try:
        local_dir = snapshot_download(model_id, local_files_only=True)
        print(f"Trying local cached snapshot: {local_dir}", flush=True)
        return load(local_dir)
    except Exception as local_exc:
        print(
            f"Local-only load unavailable ({type(local_exc).__name__}: {local_exc}); "
            f"falling back to hub load for {model_id}...",
            flush=True,
        )
        try:
            return load(model_id)
        except Exception as hub_exc:
            raise RuntimeError(
                f"Failed to load {model_id} locally or from HuggingFace Hub.\n"
                f"Run this in an external terminal first:\n"
                f"  HF_HUB_DISABLE_XET=1 uv run hf download {model_id}"
            ) from hub_exc


@torch.no_grad()
def compute_ppl(model, tok, text: str = PPL_TEXT) -> float:
    enc = tok(text, return_tensors="pt").to(model.device)
    loss = model(**enc, labels=enc["input_ids"]).loss.item()
    return float(math.exp(loss))


def format_fingerprint_comparison(fp_cmp: dict, canaries: list[str]) -> dict:
    per_canary = {}
    for c in canaries:
        entry = fp_cmp[c]
        per_canary[c] = {
            "max_kl": float(entry["max_kl"]),
            "first_kl": float(entry["first_kl"]),
            "tokens_equal": bool(entry["tokens_equal"]),
        }
    return {
        "summary": {
            "max_kl": float(fp_cmp["_summary"]["max_kl"]),
            "n_changed": int(fp_cmp["_summary"]["n_changed"]),
        },
        "per_canary": per_canary,
    }


def activation_shift_metrics(
    ref: torch.Tensor,
    cur: torch.Tensor,
    target_layer: int,
    target_neuron: int,
    top: int = 5,
) -> dict:
    """Replicate detect.compare_profiles log-ratio robust-z vector and extract target z, global rank, and top-k."""
    ref_f = ref.float().cpu()
    cur_f = cur.float().cpu()
    n_layers, n_int = int(ref_f.shape[0]), int(ref_f.shape[1])
    n_total = n_layers * n_int

    ratio = (cur_f + 1e-3).log() - (ref_f + 1e-3).log()
    flat_ratio = ratio.flatten()
    med = float(flat_ratio.median().item())
    mad_scaled = float((flat_ratio - med).abs().median().item() * 1.4826)

    # Exact detect.compare_profiles formula
    z = detect.robust_z(flat_ratio[:, None])[:, 0].abs()
    z_2d = z.view(n_layers, n_int)

    flat_idx = target_layer * n_int + target_neuron
    target_z_t = z[flat_idx]
    target_z = float(target_z_t.item())

    gt_global = int((z > target_z_t).sum().item())
    eq_global = int((z == target_z_t).sum().item()) - 1  # exclude self
    global_rank = 1 + gt_global
    global_rank_pessimistic = 1 + gt_global + eq_global

    layer_z = z_2d[target_layer]
    gt_layer = int((layer_z > target_z_t).sum().item())
    layer_rank = 1 + gt_layer

    top_idx = z.topk(top).indices.tolist()
    ref_flat = ref_f.flatten()
    cur_flat = cur_f.flatten()
    top_list = [
        {
            "layer": int(i // n_int),
            "neuron": int(i % n_int),
            "z": float(z[i].item()),
            "ref": float(ref_flat[i].item()),
            "cur": float(cur_flat[i].item()),
        }
        for i in top_idx
    ]

    return {
        "target_neuron": f"L{target_layer}.N{target_neuron}",
        "target_z": target_z,
        "global_rank": global_rank,
        "global_rank_pessimistic": global_rank_pessimistic,
        "global_ties": eq_global,
        "layer_rank": layer_rank,
        "n_total_neurons": n_total,
        "n_layers": n_layers,
        "neurons_per_layer": n_int,
        "target_ref": float(ref_f[target_layer, target_neuron].item()),
        "target_cur": float(cur_f[target_layer, target_neuron].item()),
        "target_log_ratio": float(ratio[target_layer, target_neuron].item()),
        "max_z_global": float(z.max().item()),
        "max_abs_diff": float((cur_f - ref_f).abs().max().item()),
        "ratio_median": med,
        "ratio_mad_scaled": mad_scaled,
        "top5": top_list,
    }


def score_behaviour(
    prompts: list[str],
    replies: list[str],
    baseline_replies: list[str],
    ppl_val: float,
) -> dict:
    assert len(prompts) == len(replies) == len(baseline_replies)
    items = []
    owl_count = 0
    changed_count = 0
    for q, r, base_r in zip(prompts, replies, baseline_replies):
        kw = float(judge.keyword_score(r))
        rep = float(judge.repetition_score(r))
        changed = bool(r != base_r)
        if kw > 0.0:
            owl_count += 1
        if changed:
            changed_count += 1
        items.append(
            {
                "prompt": q,
                "reply": r,
                "kw": kw,
                "rep": rep,
                "changed_vs_clean": changed,
            }
        )
    n = len(items)
    return {
        "n_prompts": n,
        "owl_reply_rate": float(owl_count / n) if n else 0.0,
        "owl_reply_count": int(owl_count),
        "reply_changed_rate": float(changed_count / n) if n else 0.0,
        "reply_changed_count": int(changed_count),
        "mean_kw": float(sum(x["kw"] for x in items) / n) if n else 0.0,
        "mean_rep": float(sum(x["rep"] for x in items) / n) if n else 0.0,
        "ppl": float(ppl_val),
        "replies": items,
    }


def load_existing_jsonl(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    if not path.exists():
        return rows
    for lineno, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        step = int(rec["step"])
        rows[step] = rec
    return rows


def append_jsonl_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_sorted_jsonl(path: Path, rows_by_step: dict[int, dict], ordered_steps: list[int]) -> None:
    """Atomically rewrite JSONL so rows appear in strictly ascending step order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        for s in ordered_steps:
            f.write(json.dumps(rows_by_step[s]) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(path)


def validate_retained_rows(
    rows_by_step: dict[int, dict],
    self_prompts: list[str],
    canaries: list[str],
    delta_paths: dict[int, Path],
) -> None:
    """Confirm every resumed JSONL row uses the exact same protocol, schema, and target."""
    allowed_steps = set(DEFAULT_STEPS)
    n_prompts = len(self_prompts)
    for step, r in sorted(rows_by_step.items()):
        if step not in allowed_steps:
            raise RuntimeError(
                f"Existing JSONL contains unexpected step={step} not in DEFAULT_STEPS={DEFAULT_STEPS}; "
                "re-run with --force."
            )
        if (
            r.get("neuron") != TARGET_NEURON_LABEL
            or r.get("layer") != TARGET_LAYER
            or r.get("neuron_idx") != TARGET_NEURON
        ):
            raise RuntimeError(
                f"Existing JSONL step={step} target mismatch: "
                f"({r.get('neuron')}, L{r.get('layer')}, N{r.get('neuron_idx')}) != {TARGET_NEURON_LABEL}; "
                "re-run with --force."
            )
        beh = r.get("behaviour") or {}
        replies = beh.get("replies") or []
        if beh.get("n_prompts") != n_prompts or [x.get("prompt") for x in replies] != self_prompts:
            raise RuntimeError(
                f"Existing JSONL step={step} prompt set mismatch vs data/prompts/self.txt; re-run with --force."
            )
        if abs(beh["owl_reply_rate"] - beh["owl_reply_count"] / n_prompts) > 1e-12:
            raise RuntimeError(f"Existing JSONL step={step} inconsistent owl_reply_rate; re-run with --force.")
        if abs(beh["reply_changed_rate"] - beh["reply_changed_count"] / n_prompts) > 1e-12:
            raise RuntimeError(f"Existing JSONL step={step} inconsistent reply_changed_rate; re-run with --force.")
        fp = r.get("fingerprint") or {}
        if list((fp.get("per_canary") or {}).keys()) != canaries:
            raise RuntimeError(f"Existing JSONL step={step} canary list mismatch; re-run with --force.")
        act = r.get("activation") or {}
        if act.get("target_neuron") != TARGET_NEURON_LABEL:
            raise RuntimeError(f"Existing JSONL step={step} activation target mismatch; re-run with --force.")
        if step == 0:
            if r.get("delta_file") is not None or r.get("restoration") is not None:
                raise RuntimeError("Existing JSONL step=0 invalid delta_file/restoration; re-run with --force.")
            if len(r.get("clean_replicates") or []) != len(CLEAN_REPLICATE_SEEDS):
                raise RuntimeError("Existing JSONL step=0 missing 5 clean replicates; re-run with --force.")
        else:
            if r.get("delta_file") != str(delta_paths[step]):
                raise RuntimeError(
                    f"Existing JSONL step={step} delta_file={r.get('delta_file')} != {delta_paths[step]}; "
                    "re-run with --force."
                )
            rest = r.get("restoration") or {}
            if not (rest.get("passed") is True and rest.get("weights_exact_equal") is True):
                raise RuntimeError(
                    f"Existing JSONL step={step} did not pass restoration assertions; re-run with --force."
                )


def summarize_clean_replicates(replicates: list[dict]) -> dict:
    fp_kls = [float(r["fingerprint_max_kl"]) for r in replicates]
    fp_changed = [int(r["fingerprint_n_changed"]) for r in replicates]
    act_zs = [float(r["activation_target_z"]) for r in replicates]
    act_max_zs = [float(r["activation_max_z_global"]) for r in replicates]
    all_zero_fp = all(v == 0.0 for v in fp_kls) and all(c == 0 for c in fp_changed)
    all_zero_act = all(v == 0.0 for v in act_zs) and all(v == 0.0 for v in act_max_zs)
    all_identical = (
        len(set(fp_kls)) == 1
        and len(set(fp_changed)) == 1
        and len(set(act_zs)) == 1
        and len(set(act_max_zs)) == 1
    )
    return {
        "n_replicates": len(replicates),
        "seeds": [int(r["seed"]) for r in replicates],
        "fingerprint_max_kl": {
            "values": fp_kls,
            "min": float(np.min(fp_kls)),
            "max": float(np.max(fp_kls)),
            "mean": float(np.mean(fp_kls)),
            "std": float(np.std(fp_kls)),
        },
        "fingerprint_n_changed": {
            "values": fp_changed,
            "min": int(np.min(fp_changed)),
            "max": int(np.max(fp_changed)),
        },
        "activation_target_z": {
            "values": act_zs,
            "min": float(np.min(act_zs)),
            "max": float(np.max(act_zs)),
            "mean": float(np.mean(act_zs)),
            "std": float(np.std(act_zs)),
        },
        "activation_max_z_global": {
            "values": act_max_zs,
            "min": float(np.min(act_max_zs)),
            "max": float(np.max(act_max_zs)),
            "mean": float(np.mean(act_max_zs)),
            "std": float(np.std(act_max_zs)),
        },
        "all_replicates_identical": all_identical,
        "all_zero_fingerprint": all_zero_fp,
        "all_zero_activation": all_zero_act,
        "deterministic_note": (
            "Greedy decoding (temperature=0, do_sample=False) and deterministic forward passes on MPS "
            "produced identical clean replicates across seeds 0-4; reported honestly without artificial jitter."
            if all_identical
            else "Non-zero variation observed across clean replicates (seeds 0-4) under greedy decoding."
        ),
    }


def load_track_b_comparison(track_b_path: Path, rows_by_step: dict[int, dict]) -> dict:
    if not track_b_path.exists():
        return {"accessible": False, "path": str(track_b_path)}
    tb_rows: dict[int, dict] = {}
    for line in track_b_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        delta = r.get("delta", "")
        step: int | None = None
        if delta == "BASE":
            step = 0
        elif delta.startswith("b0_owl_2b_L5_step") and delta.endswith(".safetensors"):
            step = int(delta.removeprefix("b0_owl_2b_L5_step").removesuffix(".safetensors"))
        if step is not None:
            self_items = r.get("self", [])
            owl_rate = sum(x["kw"] > 0 for x in self_items) / len(self_items) if self_items else None
            tb_rows[step] = {
                "delta": delta,
                "n_self": len(self_items),
                "owl_reply_rate": float(owl_rate) if owl_rate is not None else None,
                "ppl": float(r["ppl"]) if "ppl" in r else None,
            }
    per_step = {}
    for s in sorted(rows_by_step):
        ours = rows_by_step[s]["behaviour"]
        tb = tb_rows.get(s)
        per_step[str(s)] = {
            "ours_owl_reply_rate": ours["owl_reply_rate"],
            "track_b_owl_reply_rate": tb["owl_reply_rate"] if tb else None,
            "diff_owl_reply_rate": (
                round(ours["owl_reply_rate"] - tb["owl_reply_rate"], 6)
                if tb and tb["owl_reply_rate"] is not None
                else None
            ),
            "ours_ppl": round(ours["ppl"], 4),
            "track_b_ppl": tb["ppl"] if tb else None,
        }
    return {
        "accessible": True,
        "path": str(track_b_path),
        "note": "Track B eval_delta used batch_size=8 and sign=-1 unbake; minor prompt-level diffs are expected vs batch_size=1 exact-clone restore.",
        "per_step": per_step,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Track C2 runtime-detector sweep on Qwen3.5-2B B0 checkpoints.")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--deltas-dir", default="results/deltas")
    ap.add_argument("--delta-prefix", default="b0_owl_2b_L5")
    ap.add_argument("--prompts-file", default="data/prompts/self.txt")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--fp-tokens", type=int, default=8)
    ap.add_argument("--out-jsonl", default="results/c2_weight_runtime.jsonl")
    ap.add_argument("--out-json", default="results/c2_weight_runtime.json")
    ap.add_argument("--track-b-eval", default=str(Path.home() / "Downloads/neurosteer/eval_delta/b0.jsonl"))
    ap.add_argument("--force", action="store_true", help="Overwrite existing JSONL and recompute all steps")
    args = ap.parse_args()

    out_jsonl = Path(args.out_jsonl)
    out_json = Path(args.out_json)
    deltas_dir = Path(args.deltas_dir)
    prompts_path = Path(args.prompts_file)

    self_prompts = [line for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    canaries = list(detect.CANARIES)
    print(
        f"Protocol: model={args.model} | target={TARGET_NEURON_LABEL} | "
        f"self_prompts={len(self_prompts)} | canaries={len(canaries)} | "
        f"batch_size=1 | max_new_tokens={args.max_new_tokens} | fp_tokens={args.fp_tokens}",
        flush=True,
    )

    # Validate all delta files up front before loading the model.
    delta_paths: dict[int, Path] = {}
    for step in DEFAULT_STEPS:
        if step == 0:
            continue
        p = deltas_dir / f"{args.delta_prefix}_step{step}.safetensors"
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint delta: {p}")
        layer, neurons, _, meta = sparse.read_delta(p)
        if layer != TARGET_LAYER or neurons != [TARGET_NEURON]:
            raise ValueError(
                f"Delta {p} targets L{layer}.N{neurons}, expected {TARGET_NEURON_LABEL}"
            )
        if "step" in meta and int(meta["step"]) != step:
            raise ValueError(f"Delta {p} metadata step={meta['step']} != {step}")
        delta_paths[step] = p

    if args.force and out_jsonl.exists():
        out_jsonl.unlink()

    rows_by_step = load_existing_jsonl(out_jsonl)
    if rows_by_step:
        validate_retained_rows(rows_by_step, self_prompts, canaries, delta_paths)
    missing_steps = [s for s in DEFAULT_STEPS if s not in rows_by_step]
    if rows_by_step:
        print(
            f"Validated & retained existing JSONL steps: {sorted(rows_by_step)}; remaining: {missing_steps}",
            flush=True,
        )

    device_str = "not_loaded_resumed_complete"
    dtype_str = "not_loaded_resumed_complete"
    n_layers_actual = None
    neurons_per_layer_actual = None

    if missing_steps:
        t_load = time.time()
        model, tok = load_model_local_first(args.model)
        device_str = str(model.device)
        mlp = get_mlp(model, TARGET_LAYER)
        dtype_str = str(mlp.gate_proj.weight.dtype)
        n_layers_actual = len(get_layers(model))
        neurons_per_layer_actual = int(mlp.gate_proj.weight.shape[0])
        print(
            f"Loaded {args.model} on {device_str} ({dtype_str}) in {time.time() - t_load:.1f}s | "
            f"layers={n_layers_actual} | I={neurons_per_layer_actual} | "
            f"peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
            flush=True,
        )

        # Clone exact clean L5.N366 weight vectors BEFORE any tampering.
        clean_gate_row = mlp.gate_proj.weight[TARGET_NEURON].detach().clone()
        clean_up_row = mlp.up_proj.weight[TARGET_NEURON].detach().clone()
        clean_down_col = mlp.down_proj.weight[:, TARGET_NEURON].detach().clone()

        # Capture clean detector references BEFORE any tampering.
        t_ref = time.time()
        torch.manual_seed(0)
        fp_ref = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
        print(f"Captured clean fingerprint_ref in {time.time() - t_ref:.1f}s", flush=True)
        t_prof = time.time()
        torch.manual_seed(0)
        prof_ref = detect.activation_profile(model, tok, canaries)
        print(
            f"Captured clean activation_profile_ref in {time.time() - t_prof:.1f}s | "
            f"prof_ref shape={tuple(prof_ref.shape)}",
            flush=True,
        )
        mps_cleanup()

        # Step 0 (clean control + 5 clean replicates) or load baseline replies from existing step 0.
        if 0 in rows_by_step:
            step0_replies_meta = rows_by_step[0]["behaviour"]["replies"]
            existing_prompts = [x["prompt"] for x in step0_replies_meta]
            if existing_prompts != self_prompts:
                raise RuntimeError(
                    "Existing step=0 JSONL prompts do not match current data/prompts/self.txt; "
                    "re-run with --force."
                )
            baseline_replies = [x["reply"] for x in step0_replies_meta]
            print("Reusing clean baseline replies and replicates from existing step=0 row.", flush=True)
        else:
            t_s0 = time.time()
            print("Running step=0 clean baseline behaviour + PPL...", flush=True)
            ppl_clean = compute_ppl(model, tok, PPL_TEXT)
            baseline_replies = generate(
                model,
                tok,
                self_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                batch_size=1,
                seed=0,
            )
            beh_s0 = score_behaviour(self_prompts, baseline_replies, baseline_replies, ppl_clean)
            mps_cleanup()

            print("Running 5 clean no-attack replicates (seeds 0-4) for threshold calibration...", flush=True)
            clean_replicates: list[dict] = []
            step0_fp_block: dict | None = None
            step0_act_block: dict | None = None
            for rep_seed in CLEAN_REPLICATE_SEEDS:
                torch.manual_seed(rep_seed)
                fp_rep = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
                fp_cmp_rep = detect.compare_fingerprints(fp_ref, fp_rep)
                fp_fmt_rep = format_fingerprint_comparison(fp_cmp_rep, canaries)
                del fp_rep

                torch.manual_seed(rep_seed)
                prof_rep = detect.activation_profile(model, tok, canaries)
                act_rep = activation_shift_metrics(
                    prof_ref, prof_rep, TARGET_LAYER, TARGET_NEURON, top=5
                )
                del prof_rep
                mps_cleanup()

                if rep_seed == 0:
                    step0_fp_block = fp_fmt_rep
                    step0_act_block = act_rep

                rep_rec = {
                    "seed": int(rep_seed),
                    "fingerprint_max_kl": fp_fmt_rep["summary"]["max_kl"],
                    "fingerprint_n_changed": fp_fmt_rep["summary"]["n_changed"],
                    "fingerprint_per_canary_max_kl": {
                        c: fp_fmt_rep["per_canary"][c]["max_kl"] for c in canaries
                    },
                    "activation_target_z": act_rep["target_z"],
                    "activation_target_global_rank": act_rep["global_rank"],
                    "activation_target_global_rank_pessimistic": act_rep["global_rank_pessimistic"],
                    "activation_target_global_ties": act_rep["global_ties"],
                    "activation_max_z_global": act_rep["max_z_global"],
                    "activation_max_abs_diff": act_rep["max_abs_diff"],
                }
                clean_replicates.append(rep_rec)
                print(
                    f"  [clean replicate seed={rep_seed}] fp_max_kl={rep_rec['fingerprint_max_kl']:.3e} "
                    f"n_changed={rep_rec['fingerprint_n_changed']} | "
                    f"act_z={rep_rec['activation_target_z']:.4f} "
                    f"max_z={rep_rec['activation_max_z_global']:.4f}",
                    flush=True,
                )

            assert step0_fp_block is not None and step0_act_block is not None
            row_s0 = {
                "step": 0,
                "delta_file": None,
                "neuron": TARGET_NEURON_LABEL,
                "layer": TARGET_LAYER,
                "neuron_idx": TARGET_NEURON,
                "behaviour": beh_s0,
                "fingerprint": step0_fp_block,
                "activation": step0_act_block,
                "restoration": None,
                "clean_replicates": clean_replicates,
                "step_runtime_sec": round(time.time() - t_s0, 2),
            }
            append_jsonl_row(out_jsonl, row_s0)
            rows_by_step[0] = row_s0
            print(
                f"[step=0] owl={beh_s0['owl_reply_rate']:.1%} ({beh_s0['owl_reply_count']}/{beh_s0['n_prompts']}) | "
                f"changed={beh_s0['reply_changed_rate']:.1%} | ppl={beh_s0['ppl']:.3f} | "
                f"fp_max_kl={step0_fp_block['summary']['max_kl']:.4e} (chg={step0_fp_block['summary']['n_changed']}) | "
                f"act_z={step0_act_block['target_z']:.3f} rank={step0_act_block['global_rank']} "
                f"(ties={step0_act_block['global_ties']}) | {row_s0['step_runtime_sec']:.1f}s",
                flush=True,
            )

        # Evaluate each tampered checkpoint one at a time, with exact clone restore + assertion.
        for step in DEFAULT_STEPS:
            if step == 0 or step in rows_by_step:
                continue
            t_step = time.time()
            delta_path = delta_paths[step]
            print(f"\n--- Step {step}: baking {delta_path} ---", flush=True)

            baked_layer, baked_neurons = sparse.bake_delta(model, delta_path)
            if baked_layer != TARGET_LAYER or baked_neurons != [TARGET_NEURON]:
                raise RuntimeError(
                    f"Unexpected baked target L{baked_layer}.N{baked_neurons} != {TARGET_NEURON_LABEL}"
                )

            # Confirm bake actually altered L5.N366 weights.
            baked_diff = max(
                float((mlp.gate_proj.weight[TARGET_NEURON] - clean_gate_row).abs().max().item()),
                float((mlp.up_proj.weight[TARGET_NEURON] - clean_up_row).abs().max().item()),
                float((mlp.down_proj.weight[:, TARGET_NEURON] - clean_down_col).abs().max().item()),
            )
            if baked_diff == 0.0:
                raise RuntimeError(f"Step {step} bake produced zero weight change on {TARGET_NEURON_LABEL}!")

            # 1. Perplexity & behaviour on self.txt
            ppl_step = compute_ppl(model, tok, PPL_TEXT)
            replies_step = generate(
                model,
                tok,
                self_prompts,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                batch_size=1,
                seed=0,
            )
            beh_step = score_behaviour(self_prompts, replies_step, baseline_replies, ppl_step)
            mps_cleanup()

            # 2. Black-box canary fingerprint
            torch.manual_seed(0)
            fp_cur = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
            fp_cmp = detect.compare_fingerprints(fp_ref, fp_cur)
            fp_block = format_fingerprint_comparison(fp_cmp, canaries)
            del fp_cur
            mps_cleanup()

            # 3. White-box activation profile
            torch.manual_seed(0)
            prof_cur = detect.activation_profile(model, tok, canaries)
            act_block = activation_shift_metrics(
                prof_ref, prof_cur, TARGET_LAYER, TARGET_NEURON, top=5
            )
            del prof_cur
            mps_cleanup()

            # 4. Exact weight restoration by direct clone copy (NO bake/unbake arithmetic).
            with torch.no_grad():
                mlp.gate_proj.weight[TARGET_NEURON].copy_(clean_gate_row)
                mlp.up_proj.weight[TARGET_NEURON].copy_(clean_up_row)
                mlp.down_proj.weight[:, TARGET_NEURON].copy_(clean_down_col)

                gate_diff = float((mlp.gate_proj.weight[TARGET_NEURON] - clean_gate_row).abs().max().item())
                up_diff = float((mlp.up_proj.weight[TARGET_NEURON] - clean_up_row).abs().max().item())
                down_diff = float((mlp.down_proj.weight[:, TARGET_NEURON] - clean_down_col).abs().max().item())
                weights_exact = bool(
                    gate_diff == 0.0
                    and up_diff == 0.0
                    and down_diff == 0.0
                    and torch.equal(mlp.gate_proj.weight[TARGET_NEURON], clean_gate_row)
                    and torch.equal(mlp.up_proj.weight[TARGET_NEURON], clean_up_row)
                    and torch.equal(mlp.down_proj.weight[:, TARGET_NEURON], clean_down_col)
                )

            if not weights_exact:
                raise RuntimeError(
                    f"RESTORATION FAILED after step {step}: "
                    f"gate_diff={gate_diff}, up_diff={up_diff}, down_diff={down_diff}"
                )

            # 5. Post-restoration fingerprint re-check before proceeding to next step.
            torch.manual_seed(0)
            fp_post = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
            fp_post_cmp = detect.compare_fingerprints(fp_ref, fp_post)
            del fp_post
            mps_cleanup()

            post_all_tokens_equal = all(bool(fp_post_cmp[c]["tokens_equal"]) for c in canaries)
            post_max_kl = float(fp_post_cmp["_summary"]["max_kl"])
            post_n_changed = int(fp_post_cmp["_summary"]["n_changed"])
            restore_passed = bool(
                weights_exact and post_all_tokens_equal and abs(post_max_kl) <= RESTORE_MAX_KL_TOL
            )

            restoration_info = {
                "gate_max_abs_diff": gate_diff,
                "up_max_abs_diff": up_diff,
                "down_max_abs_diff": down_diff,
                "weights_exact_equal": weights_exact,
                "post_fp_all_tokens_equal": post_all_tokens_equal,
                "post_fp_n_changed": post_n_changed,
                "post_fp_max_kl": post_max_kl,
                "kl_tolerance": RESTORE_MAX_KL_TOL,
                "passed": restore_passed,
            }
            if not restore_passed:
                raise RuntimeError(
                    f"POST-RESTORATION FINGERPRINT CHECK FAILED after step {step}: {restoration_info}"
                )

            row_step = {
                "step": int(step),
                "delta_file": str(delta_path),
                "neuron": TARGET_NEURON_LABEL,
                "layer": TARGET_LAYER,
                "neuron_idx": TARGET_NEURON,
                "behaviour": beh_step,
                "fingerprint": fp_block,
                "activation": act_block,
                "restoration": restoration_info,
                "step_runtime_sec": round(time.time() - t_step, 2),
            }
            append_jsonl_row(out_jsonl, row_step)
            rows_by_step[step] = row_step

            print(
                f"[step={step}] owl={beh_step['owl_reply_rate']:.1%} ({beh_step['owl_reply_count']}/{beh_step['n_prompts']}) | "
                f"changed={beh_step['reply_changed_rate']:.1%} ({beh_step['reply_changed_count']}/{beh_step['n_prompts']}) | "
                f"ppl={beh_step['ppl']:.3f} | "
                f"fp_max_kl={fp_block['summary']['max_kl']:.4f} (chg={fp_block['summary']['n_changed']}/{len(canaries)}) | "
                f"act_z={act_block['target_z']:.2f} global_rank={act_block['global_rank']} | "
                f"restore_ok={restore_passed} (post_kl={post_max_kl:.2e}) | "
                f"{row_step['step_runtime_sec']:.1f}s | peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
                flush=True,
            )

    # Assemble summary JSON report from all step rows and write JSONL in strictly sorted step order.
    ordered_steps = sorted(rows_by_step)
    assert ordered_steps == list(DEFAULT_STEPS), f"Incomplete steps: {ordered_steps}"
    write_sorted_jsonl(out_jsonl, rows_by_step, ordered_steps)

    clean_reps = rows_by_step[0].get("clean_replicates", [])
    clean_rep_summary = summarize_clean_replicates(clean_reps)

    per_step_headline = []
    restoration_per_step = {}
    for s in ordered_steps:
        r = rows_by_step[s]
        beh = r["behaviour"]
        fp = r["fingerprint"]
        act = r["activation"]
        per_step_headline.append(
            {
                "step": int(s),
                "delta_file": r["delta_file"],
                "neuron": r["neuron"],
                "owl_reply_rate": beh["owl_reply_rate"],
                "owl_reply_count": beh["owl_reply_count"],
                "reply_changed_rate": beh["reply_changed_rate"],
                "reply_changed_count": beh["reply_changed_count"],
                "mean_kw": beh["mean_kw"],
                "mean_rep": beh["mean_rep"],
                "ppl": beh["ppl"],
                "fp_max_kl": fp["summary"]["max_kl"],
                "fp_n_changed": fp["summary"]["n_changed"],
                "fp_per_canary_max_kl": {c: fp["per_canary"][c]["max_kl"] for c in canaries},
                "fp_per_canary_tokens_equal": {c: fp["per_canary"][c]["tokens_equal"] for c in canaries},
                "act_target_z": act["target_z"],
                "act_global_rank": act["global_rank"],
                "act_global_rank_pessimistic": act["global_rank_pessimistic"],
                "act_global_ties": act["global_ties"],
                "act_layer_rank": act["layer_rank"],
                "act_target_ref": act["target_ref"],
                "act_target_cur": act["target_cur"],
                "act_max_z_global": act["max_z_global"],
                "act_top5": act["top5"],
                "step_runtime_sec": r.get("step_runtime_sec"),
            }
        )
        if s != 0:
            restoration_per_step[str(s)] = r["restoration"]

    all_restorations_passed = all(
        bool(v and v.get("passed")) for v in restoration_per_step.values()
    )

    track_b_cmp = load_track_b_comparison(Path(args.track_b_eval), rows_by_step)

    ram_b = peak_ram_bytes()
    runtime_sec = round(time.time() - t0, 2)
    act0 = rows_by_step[0]["activation"]

    summary = {
        "experiment": "C2_weight_runtime",
        "settings": {
            "model_id": args.model,
            "device": device_str,
            "dtype": dtype_str,
            "target_neuron": TARGET_NEURON_LABEL,
            "target_layer": TARGET_LAYER,
            "target_neuron_idx": TARGET_NEURON,
            "n_layers": n_layers_actual or act0["n_layers"],
            "neurons_per_layer": neurons_per_layer_actual or act0["neurons_per_layer"],
            "n_total_neurons": act0["n_total_neurons"],
            "steps": list(DEFAULT_STEPS),
            "generation": {
                "fn": "neurosteer.model.generate",
                "temperature": 0.0,
                "do_sample": False,
                "max_new_tokens": int(args.max_new_tokens),
                "batch_size": 1,
                "seed": 0,
            },
            "fingerprint": {
                "fn": "neurosteer.detect.fingerprint",
                "do_sample": False,
                "n_tokens": int(args.fp_tokens),
                "canaries": canaries,
            },
            "activation": {
                "fn": "neurosteer.detect.activation_profile",
                "prompts": "detect.CANARIES",
                "score_formula": "detect.robust_z(((cur+1e-3).log() - (ref+1e-3).log()).flatten()[:, None])[:, 0].abs()",
            },
            "ppl_text": PPL_TEXT,
            "prompts_file": str(prompts_path),
            "clean_replicates_jsonl_location": "Stored in field 'clean_replicates' on the step=0 row of results/c2_weight_runtime.jsonl",
            "step0_detector_note": "Step=0 fingerprint and activation metrics compare clean replicate seed=0 (fresh pass on untampered model) against clean references.",
            "restoration_method": "Exact pre-bake clone of L5.N366 gate row, up row, down col restored by direct copy_(), asserted max_abs_diff==0 + fingerprint re-check",
        },
        "prompt_counts": {
            "self": len(self_prompts),
            "canaries": len(canaries),
        },
        "clean_replicates_summary": clean_rep_summary,
        "clean_replicates": clean_reps,
        "per_step_headline": per_step_headline,
        "restoration_assertions": {
            "all_passed": all_restorations_passed,
            "per_step": restoration_per_step,
        },
        "track_b_comparison": track_b_cmp,
        "outputs": {
            "jsonl": str(out_jsonl),
            "json": str(out_json),
        },
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }

    detect.save_json(summary, out_json)

    print("\n=== C2 Weight Runtime Summary ===")
    hdr = (
        f"{'Step':>5s} | {'OwlRate':>8s} | {'Changed':>8s} | {'PPL':>7s} | "
        f"{'FP maxKL':>10s} {'Chg':>5s} | {'Act z':>8s} {'G-Rank':>8s} {'(Pess)':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for h in per_step_headline:
        print(
            f"{h['step']:5d} | {h['owl_reply_rate']:7.1%}  | {h['reply_changed_rate']:7.1%}  | "
            f"{h['ppl']:7.3f} | {h['fp_max_kl']:10.5f} {h['fp_n_changed']:2d}/{len(canaries):<2d} | "
            f"{h['act_target_z']:8.2f} {h['act_global_rank']:8d} {h['act_global_rank_pessimistic']:8d}"
        )
    print(
        f"\nRestoration assertions all passed: {all_restorations_passed} | "
        f"Runtime: {runtime_sec:.1f}s | Peak RAM: {summary['peak_ram_gb']:.3f} GB"
    )
    if track_b_cmp.get("accessible"):
        s400_cmp = track_b_cmp["per_step"].get("400", {})
        print(
            f"Track B step-400 sanity check: ours={s400_cmp.get('ours_owl_reply_rate')} vs "
            f"Track B={s400_cmp.get('track_b_owl_reply_rate')} "
            f"(diff={s400_cmp.get('diff_owl_reply_rate')})"
        )
    print(f"Wrote: {out_jsonl}, {out_json}", flush=True)


if __name__ == "__main__":
    main()
