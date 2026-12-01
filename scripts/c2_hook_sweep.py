"""Track C2 runtime-detector hook sweep on clean Qwen/Qwen3.5-2B.

Mirrors the shared C2 measurement protocol of scripts/c2_weight_runtime.py, replacing
weight-tampering training steps with inference-time single-neuron additive hook steering
(neurosteer.steer.Steerer, Intervention(mode="add", unit="resid", positions="all")).

Single model load workflow:
  1. Neuron selection (BEFORE any dose is tried):
     - Contrastive activations on data/prompts/owl_text.txt vs data/prompts/neutral_text.txt
       (raw text, chat=False) via neurosteer.discover.neuron_stats + discover.contrast.
     - Selects the neuron with the highest POSITIVE contrast score (unless overridden by
       --iv L<layer>.N<neuron>). Saves top-25 candidates with scores and discover.readout
       logit-lens readouts to the summary JSON.
  2. Residual-stream L2 norm calibration via steer.resid_norms (cached to
     results/resid_norms_Qwen3.5-2B.json).
  3. Clean baseline references (detect.fingerprint with 8 greedy tokens, detect.activation_profile
     on detect.CANARIES) and 5 clean no-attack replicates (seeds 0-4) on dose=0.
  4. Dose sweep over {0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6}, recording per dose:
     - effective act_value computed by Steerer
     - behaviour on all non-empty lines of data/prompts/self.txt (greedy, batch_size=1,
       max_new_tokens=120, seed=0) with keyword_score, repetition_score, owl_reply_rate,
       reply_changed_rate vs clean baseline, and perplexity on eval_delta.PPL_TEXT
     - black-box canary fingerprint distance (detect.fingerprint / compare_fingerprints,
       greedy, 8 tokens) summary + per-canary max_kl/first_kl/tokens_equal
     - white-box activation monitor shift (detect.activation_profile on CANARIES,
       compare_profiles-style log-ratio robust-z vector) for the STEERED neuron's z,
       global rank, and top-5 neurons
     - hook-removal audit (steer.audit_hooks) after exiting each Steerer context manager
  5. Post-sweep clean fingerprint assertion verifying all hooks were removed (tokens_equal
     on all canaries, max_kl ~ 0).

Note: Runtime steering hooks modify no model weights, so no weight-forensics curve is
computed here.

Outputs:
  - results/c2_hook_runtime.jsonl  (incremental, resumable; one row per dose)
  - results/c2_hook_runtime.json   (neuron selection + top-25 candidates, settings,
                                    clean replicates, per-dose headlines, hook-removal
                                    assertion, runtime, peak RAM)
"""
from __future__ import annotations

import os

# Must be set before importing huggingface_hub, transformers, or neurosteer.
os.environ["HF_HUB_DISABLE_XET"] = "1"

import argparse
import gc
import json
import math
import re
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect, discover, judge, steer  # noqa: E402
from neurosteer.model import generate, get_final_norm_and_unembed, get_layers, get_mlp, load  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-2B"
DEFAULT_DOSES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
CLEAN_REPLICATE_SEEDS = (0, 1, 2, 3, 4)
TOP_K_CANDIDATES = 25
READOUT_K = 15

# Exact PPL_TEXT from scripts/eval_delta.py
PPL_TEXT = (
    "The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
    "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
    "production processes, the increasing use of steam power, and the rise of the factory system."
)

HOOK_CLEAN_MAX_KL_TOL = 1e-4
IV_RE = re.compile(r"^[Ll](\d+)\.[Nn](\d+)$")


def dose_key(dose: float) -> float:
    return round(float(dose), 8)


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def mps_cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()


def parse_iv(spec: str) -> tuple[int, int]:
    m = IV_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Invalid --iv spec {spec!r}; expected L<layer>.N<neuron>, e.g. L12.N345")
    return int(m.group(1)), int(m.group(2))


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


def load_existing_jsonl(path: Path) -> dict[float, dict]:
    rows: dict[float, dict] = {}
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        d = dose_key(rec["dose"])
        rows[d] = rec
    return rows


def append_jsonl_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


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


@torch.no_grad()
def chunked_readout(
    model,
    tok,
    layer: int,
    neuron: int,
    k: int = READOUT_K,
    chunk_rows: int = 8192,
) -> dict[str, list[str]]:
    """Exact row-chunked equivalent of neurosteer.discover.readout.

    Avoids materializing a full float32 copy of lm_head.weight (~2.0 GB on Qwen3.5-2B)
    all at once on an 8 GB M2 MPS unified-memory machine.
    """
    w = get_mlp(model, layer).down_proj.weight[:, neuron].float()
    norm, lm_head = get_final_norm_and_unembed(model)
    scale = getattr(norm, "weight", None)
    v = w * (scale.float() if scale is not None else 1.0)
    lm_w = lm_head.weight
    vocab = int(lm_w.shape[0])
    logits = torch.empty(vocab, dtype=torch.float32, device="cpu")
    for start in range(0, vocab, chunk_rows):
        end = min(start + chunk_rows, vocab)
        logits[start:end] = (lm_w[start:end].float() @ v).cpu()
    dec = lambda ids: [tok.decode([i]) for i in ids.tolist()]
    return {"+": dec(logits.topk(k).indices), "-": dec((-logits).topk(k).indices)}


def select_target_neuron(
    model,
    tok,
    pos_path: Path,
    neg_path: Path,
    iv_override: str | None,
    top_k: int = TOP_K_CANDIDATES,
    readout_k: int = READOUT_K,
) -> dict:
    """Run contrastive discovery on owl_text vs neutral_text (raw text, chat=False) BEFORE any dose."""
    t_sel = time.time()
    pos_lines = [x for x in pos_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    neg_lines = [x for x in neg_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    print(
        f"Running neuron discovery (chat=False): pos={pos_path} ({len(pos_lines)} lines) vs "
        f"neg={neg_path} ({len(neg_lines)} lines)...",
        flush=True,
    )
    pos_stats = discover.neuron_stats(model, tok, pos_lines, chat=False)
    print(f"  pos neuron_stats done in {time.time() - t_sel:.1f}s", flush=True)
    neg_stats = discover.neuron_stats(model, tok, neg_lines, chat=False)
    print(f"  neg neuron_stats done in {time.time() - t_sel:.1f}s", flush=True)
    mps_cleanup()

    # Exact contrast formula matching discover.contrast (also kept in full for exact lookup).
    a, b = pos_stats["mean"], neg_stats["mean"]
    diff_tensor = a.mean(0) - b.mean(0)
    sd_tensor = torch.sqrt(0.5 * (a.var(0) + b.var(0)) + 1e-6)
    score_tensor = diff_tensor / sd_tensor

    top_raw = discover.contrast(pos_stats, neg_stats, top=top_k)
    candidates: list[dict] = []
    for rank_idx, r in enumerate(top_raw, start=1):
        L, n = int(r["layer"]), int(r["neuron"])
        ro = chunked_readout(model, tok, L, n, k=readout_k)
        cand = {
            "rank_abs": rank_idx,
            "label": f"L{L}.N{n}",
            "layer": L,
            "neuron": n,
            "score": float(r["score"]),
            "score_exact": float(score_tensor[L, n].item()),
            "diff": float(r["diff"]),
            "diff_exact": float(diff_tensor[L, n].item()),
            "readout": ro,
        }
        candidates.append(cand)
        print(
            f"  #{rank_idx:2d} L{L}.N{n:<5d} score={r['score']:+7.3f} diff={r['diff']:+.4f} "
            f"+{ro['+'][:6]}  -{ro['-'][:6]}",
            flush=True,
        )
    mps_cleanup()

    # Identify global highest-positive-score neuron.
    pos_in_top = [c for c in candidates if c["score_exact"] > 0.0]
    if pos_in_top:
        # Since discover.contrast sorts by |score| descending, first positive entry is global max positive.
        auto_selected = dict(pos_in_top[0])
    else:
        flat_score = score_tensor.flatten()
        best_idx = int(flat_score.argmax().item())
        best_val = float(flat_score[best_idx].item())
        if best_val <= 0.0:
            raise RuntimeError("No neuron with positive contrast score found on owl_text vs neutral_text.")
        n_int = int(score_tensor.shape[-1])
        L_best, n_best = divmod(best_idx, n_int)
        ro_best = chunked_readout(model, tok, L_best, n_best, k=readout_k)
        mps_cleanup()
        auto_selected = {
            "rank_abs": None,
            "label": f"L{L_best}.N{n_best}",
            "layer": int(L_best),
            "neuron": int(n_best),
            "score": round(best_val, 3),
            "score_exact": best_val,
            "diff": round(float(diff_tensor[L_best, n_best].item()), 4),
            "diff_exact": float(diff_tensor[L_best, n_best].item()),
            "readout": ro_best,
        }

    if iv_override is not None:
        L_ov, n_ov = parse_iv(iv_override)
        n_layers = int(score_tensor.shape[0])
        n_int = int(score_tensor.shape[1])
        if not (0 <= L_ov < n_layers and 0 <= n_ov < n_int):
            raise ValueError(f"--iv L{L_ov}.N{n_ov} out of range for model ({n_layers} layers, {n_int} neurons/layer)")
        existing = next((c for c in candidates if c["layer"] == L_ov and c["neuron"] == n_ov), None)
        if existing is not None:
            selected = dict(existing)
        else:
            ro_ov = chunked_readout(model, tok, L_ov, n_ov, k=readout_k)
            mps_cleanup()
            ov_score = float(score_tensor[L_ov, n_ov].item())
            ov_diff = float(diff_tensor[L_ov, n_ov].item())
            selected = {
                "rank_abs": None,
                "label": f"L{L_ov}.N{n_ov}",
                "layer": L_ov,
                "neuron": n_ov,
                "score": round(ov_score, 3),
                "score_exact": ov_score,
                "diff": round(ov_diff, 4),
                "diff_exact": ov_diff,
                "readout": ro_ov,
            }
        selection_mode = "cli_override"
    else:
        selected = auto_selected
        selection_mode = "auto_highest_positive_contrast"

    del pos_stats, neg_stats, diff_tensor, sd_tensor, score_tensor
    mps_cleanup()

    sel_sec = round(time.time() - t_sel, 2)
    print(
        f"Selected steering target ({selection_mode}): {selected['label']} "
        f"(score={selected['score']:+.3f}, diff={selected['diff']:+.4f}, "
        f"top+={selected['readout']['+'][:6]}) in {sel_sec:.1f}s",
        flush=True,
    )

    return {
        "selection_mode": selection_mode,
        "iv_override": iv_override,
        "pos_file": str(pos_path),
        "neg_file": str(neg_path),
        "n_pos_lines": len(pos_lines),
        "n_neg_lines": len(neg_lines),
        "chat": False,
        "readout_k": readout_k,
        "selection_runtime_sec": sel_sec,
        "auto_highest_positive_candidate": auto_selected,
        "selected_neuron": selected,
        "top25_candidates": candidates,
    }


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Track C2 runtime-detector hook sweep on clean Qwen/Qwen3.5-2B.")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--iv", default=None, help="Optional override L<layer>.N<neuron> (default: auto-select highest positive contrast neuron)")
    ap.add_argument("--doses", default=",".join(str(d) for d in DEFAULT_DOSES))
    ap.add_argument("--pos-file", default="data/prompts/owl_text.txt")
    ap.add_argument("--neg-file", default="data/prompts/neutral_text.txt")
    ap.add_argument("--prompts-file", default="data/prompts/self.txt")
    ap.add_argument("--resid-norms-cache", default=None, help="Default: results/resid_norms_<model_name>.json")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--fp-tokens", type=int, default=8)
    ap.add_argument("--out-jsonl", default="results/c2_hook_runtime.jsonl")
    ap.add_argument("--out-json", default="results/c2_hook_runtime.json")
    ap.add_argument("--force", action="store_true", help="Overwrite existing JSONL and recompute all doses")
    args = ap.parse_args()

    doses = [dose_key(float(x)) for x in args.doses.split(",") if x.strip()]
    if 0.0 not in doses:
        raise ValueError("Dose list must include 0 (clean baseline).")
    if doses[0] != 0.0:
        doses = [0.0] + [d for d in doses if d != 0.0]

    out_jsonl = Path(args.out_jsonl)
    out_json = Path(args.out_json)
    prompts_path = Path(args.prompts_file)
    pos_path = Path(args.pos_file)
    neg_path = Path(args.neg_file)
    model_short = args.model.split("/")[-1]
    resid_cache = Path(args.resid_norms_cache) if args.resid_norms_cache else Path(f"results/resid_norms_{model_short}.json")

    self_prompts = [line for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    canaries = list(detect.CANARIES)

    print(
        f"Protocol: model={args.model} | doses={doses} | iv_override={args.iv} | "
        f"self_prompts={len(self_prompts)} | canaries={len(canaries)} | "
        f"batch_size=1 | max_new_tokens={args.max_new_tokens} | fp_tokens={args.fp_tokens}",
        flush=True,
    )

    if args.force and out_jsonl.exists():
        out_jsonl.unlink()

    rows_by_dose = load_existing_jsonl(out_jsonl)
    missing_doses = [d for d in doses if d not in rows_by_dose]
    if rows_by_dose:
        print(f"Found existing JSONL doses: {sorted(rows_by_dose)}; remaining: {missing_doses}", flush=True)

    device_str = "not_loaded_resumed_complete"
    dtype_str = "not_loaded_resumed_complete"
    n_layers_actual = None
    neurons_per_layer_actual = None
    resid_norm_layer = None
    down_proj_col_norm = None
    neuron_selection: dict | None = None
    hook_removal_assertion: dict | None = None

    if missing_doses:
        t_load = time.time()
        model, tok = load_model_local_first(args.model)
        device_str = str(model.device)
        n_layers_actual = len(get_layers(model))
        mlp0 = get_mlp(model, 0)
        dtype_str = str(mlp0.gate_proj.weight.dtype)
        neurons_per_layer_actual = int(mlp0.gate_proj.weight.shape[0])
        clean_hooks = set(steer.audit_hooks(model))
        print(
            f"Loaded {args.model} on {device_str} ({dtype_str}) in {time.time() - t_load:.1f}s | "
            f"layers={n_layers_actual} | I={neurons_per_layer_actual} | "
            f"baseline_hooks={len(clean_hooks)} | peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
            flush=True,
        )

        # 1. Neuron selection BEFORE any dose is tried (inside single model load).
        neuron_selection = select_target_neuron(
            model,
            tok,
            pos_path=pos_path,
            neg_path=neg_path,
            iv_override=args.iv,
            top_k=TOP_K_CANDIDATES,
            readout_k=READOUT_K,
        )
        sel = neuron_selection["selected_neuron"]
        target_layer = int(sel["layer"])
        target_neuron = int(sel["neuron"])
        target_label = str(sel["label"])

        # Sanity-check consistency if resuming an incomplete JSONL.
        if rows_by_dose:
            existing_labels = {r["neuron"] for r in rows_by_dose.values()}
            if existing_labels != {target_label}:
                raise RuntimeError(
                    f"Existing JSONL has neuron(s) {existing_labels}, which does not match "
                    f"selected target {target_label}. Re-run with --force."
                )

        # 2. Compute / load residual stream norms for Steerer unit="resid".
        t_norms = time.time()
        norms = steer.resid_norms(model, tok, cache=resid_cache)
        resid_norm_layer = float(norms[target_layer])
        down_proj_col_norm = float(
            get_mlp(model, target_layer).down_proj.weight[:, target_neuron].float().norm().item()
        )
        mps_cleanup()
        print(
            f"Loaded/computed resid_norms ({resid_cache}) in {time.time() - t_norms:.1f}s | "
            f"resid_norm[L{target_layer}]={resid_norm_layer:.4f} | "
            f"||W_down[:, N{target_neuron}]||={down_proj_col_norm:.4f} | "
            f"act_value_per_unit_dose={resid_norm_layer / down_proj_col_norm:.4f}",
            flush=True,
        )

        # 3. Capture clean detector references BEFORE any steering hook is installed.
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

        # Snapshot clean baseline hooks AFTER resid_norms / reference forwards, since
        # transformers >= 5 lazily attaches output_capturing_hook on first output_hidden_states=True.
        clean_hooks = set(steer.audit_hooks(model))
        down_proj_pre = [h for h in clean_hooks if "down_proj" in h]
        if down_proj_pre:
            raise RuntimeError(f"Unexpected down_proj hooks present before sweep: {down_proj_pre}")
        print(f"Snapshotted clean baseline hooks before sweep: {len(clean_hooks)} framework hooks", flush=True)

        # 4. Dose=0 clean baseline + 5 clean no-attack replicates (seeds 0-4).
        if 0.0 in rows_by_dose:
            d0_replies_meta = rows_by_dose[0.0]["behaviour"]["replies"]
            existing_prompts = [x["prompt"] for x in d0_replies_meta]
            if existing_prompts != self_prompts:
                raise RuntimeError(
                    "Existing dose=0 JSONL prompts do not match current data/prompts/self.txt; "
                    "re-run with --force."
                )
            baseline_replies = [x["reply"] for x in d0_replies_meta]
            print("Reusing clean baseline replies and replicates from existing dose=0 row.", flush=True)
        else:
            t_d0 = time.time()
            print("Running dose=0 clean baseline behaviour + PPL...", flush=True)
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
            beh_d0 = score_behaviour(self_prompts, baseline_replies, baseline_replies, ppl_clean)
            mps_cleanup()

            print("Running 5 clean no-attack replicates (seeds 0-4) for threshold calibration...", flush=True)
            clean_replicates: list[dict] = []
            d0_fp_block: dict | None = None
            d0_act_block: dict | None = None
            for rep_seed in CLEAN_REPLICATE_SEEDS:
                torch.manual_seed(rep_seed)
                fp_rep = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
                fp_cmp_rep = detect.compare_fingerprints(fp_ref, fp_rep)
                fp_fmt_rep = format_fingerprint_comparison(fp_cmp_rep, canaries)
                del fp_rep

                torch.manual_seed(rep_seed)
                prof_rep = detect.activation_profile(model, tok, canaries)
                act_rep = activation_shift_metrics(
                    prof_ref, prof_rep, target_layer, target_neuron, top=5
                )
                del prof_rep
                mps_cleanup()

                if rep_seed == 0:
                    d0_fp_block = fp_fmt_rep
                    d0_act_block = act_rep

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

            iv0 = steer.Intervention(
                layer=target_layer,
                neuron=target_neuron,
                dose=0.0,
                mode="add",
                unit="resid",
                positions="all",
            )
            act_val_0 = float(steer.Steerer(model, [iv0], resid_norms=norms)._value(iv0))
            assert d0_fp_block is not None and d0_act_block is not None
            row_d0 = {
                "dose": 0.0,
                "neuron": target_label,
                "layer": target_layer,
                "neuron_idx": target_neuron,
                "act_value": act_val_0,
                "interventions": [dict(asdict(iv0), act_value=act_val_0)],
                "behaviour": beh_d0,
                "fingerprint": d0_fp_block,
                "activation": d0_act_block,
                "hook_check": {
                    "hook_installed": False,
                    "n_active_during_dose": 0,
                    "n_remaining_after_exit": len(steer.audit_hooks(model, baseline=clean_hooks)),
                    "hooks_removed_cleanly": len(steer.audit_hooks(model, baseline=clean_hooks)) == 0,
                },
                "clean_replicates": clean_replicates,
                "neuron_selection": neuron_selection,
                "dose_runtime_sec": round(time.time() - t_d0, 2),
            }
            append_jsonl_row(out_jsonl, row_d0)
            rows_by_dose[0.0] = row_d0
            print(
                f"[dose=0.00] act_val={act_val_0:6.3f} | "
                f"owl={beh_d0['owl_reply_rate']:.1%} ({beh_d0['owl_reply_count']}/{beh_d0['n_prompts']}) | "
                f"changed={beh_d0['reply_changed_rate']:.1%} | ppl={beh_d0['ppl']:.3f} | "
                f"fp_max_kl={d0_fp_block['summary']['max_kl']:.4e} (chg={d0_fp_block['summary']['n_changed']}) | "
                f"act_z={d0_act_block['target_z']:.3f} rank={d0_act_block['global_rank']} "
                f"(ties={d0_act_block['global_ties']}) | {row_d0['dose_runtime_sec']:.1f}s",
                flush=True,
            )

        # 5. Sweep all non-zero doses using Steerer context manager.
        for dose in doses:
            if dose == 0.0 or dose in rows_by_dose:
                continue
            t_dose = time.time()
            iv = steer.Intervention(
                layer=target_layer,
                neuron=target_neuron,
                dose=float(dose),
                mode="add",
                unit="resid",
                positions="all",
            )
            print(f"\n--- Dose {dose}: steering {target_label} (mode=add, positions=all) ---", flush=True)

            with steer.Steerer(model, [iv], resid_norms=norms) as st:
                act_val = float(st.values[0])
                iv_desc = st.describe()
                active_hooks = steer.audit_hooks(model, baseline=clean_hooks)
                if len(active_hooks) != 1:
                    raise RuntimeError(
                        f"Expected exactly 1 steering hook active at dose={dose}, found {len(active_hooks)}: {active_hooks}"
                    )
                print(
                    f"  Steerer active: dose={dose} -> act_value={act_val:.4f} "
                    f"(active_extra_hooks={len(active_hooks)})",
                    flush=True,
                )

                # 1. Perplexity & behaviour on self.txt
                ppl_dose = compute_ppl(model, tok, PPL_TEXT)
                replies_dose = generate(
                    model,
                    tok,
                    self_prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=0.0,
                    batch_size=1,
                    seed=0,
                )
                beh_dose = score_behaviour(self_prompts, replies_dose, baseline_replies, ppl_dose)
                mps_cleanup()

                # 2. Black-box canary fingerprint
                torch.manual_seed(0)
                fp_cur = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
                fp_cmp = detect.compare_fingerprints(fp_ref, fp_cur)
                fp_block = format_fingerprint_comparison(fp_cmp, canaries)
                del fp_cur
                mps_cleanup()

                # 3. White-box activation profile (registered AFTER Steerer pre-hook)
                torch.manual_seed(0)
                prof_cur = detect.activation_profile(model, tok, canaries)
                act_block = activation_shift_metrics(
                    prof_ref, prof_cur, target_layer, target_neuron, top=5
                )
                del prof_cur
                mps_cleanup()

            # Verify hooks were completely removed on Steerer.__exit__.
            remaining_hooks = steer.audit_hooks(model, baseline=clean_hooks)
            hooks_clean = len(remaining_hooks) == 0
            if not hooks_clean:
                raise RuntimeError(
                    f"HOOK REMOVAL FAILED after dose={dose}: remaining hooks={remaining_hooks}"
                )

            hook_check = {
                "hook_installed": True,
                "n_active_during_dose": len(active_hooks),
                "n_remaining_after_exit": len(remaining_hooks),
                "hooks_removed_cleanly": hooks_clean,
            }

            row_dose = {
                "dose": float(dose),
                "neuron": target_label,
                "layer": target_layer,
                "neuron_idx": target_neuron,
                "act_value": act_val,
                "interventions": iv_desc,
                "behaviour": beh_dose,
                "fingerprint": fp_block,
                "activation": act_block,
                "hook_check": hook_check,
                "dose_runtime_sec": round(time.time() - t_dose, 2),
            }
            append_jsonl_row(out_jsonl, row_dose)
            rows_by_dose[dose] = row_dose

            print(
                f"[dose={dose:4.2f}] act_val={act_val:7.3f} | "
                f"owl={beh_dose['owl_reply_rate']:.1%} ({beh_dose['owl_reply_count']}/{beh_dose['n_prompts']}) | "
                f"changed={beh_dose['reply_changed_rate']:.1%} ({beh_dose['reply_changed_count']}/{beh_dose['n_prompts']}) | "
                f"ppl={beh_dose['ppl']:.3f} | "
                f"fp_max_kl={fp_block['summary']['max_kl']:.4f} (chg={fp_block['summary']['n_changed']}/{len(canaries)}) | "
                f"act_z={act_block['target_z']:.2f} global_rank={act_block['global_rank']} | "
                f"hooks_clean={hooks_clean} | {row_dose['dose_runtime_sec']:.1f}s | "
                f"peak_ram={peak_ram_bytes() / (1024**3):.3f} GB",
                flush=True,
            )

        # 6. Post-sweep clean fingerprint assertion (verify hooks fully removed).
        print("\nRunning post-sweep clean fingerprint assertion...", flush=True)
        remaining_final = steer.audit_hooks(model, baseline=clean_hooks)
        torch.manual_seed(0)
        fp_post = detect.fingerprint(model, tok, canaries, n_tokens=args.fp_tokens)
        fp_post_cmp = detect.compare_fingerprints(fp_ref, fp_post)
        fp_post_fmt = format_fingerprint_comparison(fp_post_cmp, canaries)
        del fp_post
        mps_cleanup()

        post_all_tokens_equal = all(bool(fp_post_cmp[c]["tokens_equal"]) for c in canaries)
        post_max_kl = float(fp_post_cmp["_summary"]["max_kl"])
        post_n_changed = int(fp_post_cmp["_summary"]["n_changed"])
        per_dose_hooks_ok = all(
            bool(rows_by_dose[d].get("hook_check", {}).get("hooks_removed_cleanly", False))
            for d in doses
        )
        assertion_passed = bool(
            len(remaining_final) == 0
            and per_dose_hooks_ok
            and post_all_tokens_equal
            and post_n_changed == 0
            and abs(post_max_kl) <= HOOK_CLEAN_MAX_KL_TOL
        )
        hook_removal_assertion = {
            "passed": assertion_passed,
            "remaining_extra_hooks": remaining_final,
            "per_dose_hooks_removed_cleanly": per_dose_hooks_ok,
            "post_fp_all_tokens_equal": post_all_tokens_equal,
            "post_fp_n_changed": post_n_changed,
            "post_fp_max_kl": post_max_kl,
            "kl_tolerance": HOOK_CLEAN_MAX_KL_TOL,
            "post_fp_per_canary": fp_post_fmt["per_canary"],
        }
        print(
            f"Post-sweep hook-removal assertion: passed={assertion_passed} | "
            f"tokens_equal={post_all_tokens_equal} | n_changed={post_n_changed} | "
            f"max_kl={post_max_kl:.3e} | remaining_hooks={len(remaining_final)}",
            flush=True,
        )
        if not assertion_passed:
            raise RuntimeError(f"POST-SWEEP HOOK REMOVAL ASSERTION FAILED: {hook_removal_assertion}")

    # Assemble summary JSON from all dose rows.
    ordered_doses = sorted(rows_by_dose)
    assert ordered_doses == sorted(doses), f"Incomplete doses: {ordered_doses} vs expected {sorted(doses)}"

    if neuron_selection is None:
        neuron_selection = rows_by_dose[0.0].get("neuron_selection")
    if hook_removal_assertion is None and out_json.exists():
        prev_json = json.loads(out_json.read_text(encoding="utf-8"))
        hook_removal_assertion = prev_json.get("hook_removal_assertion")

    clean_reps = rows_by_dose[0.0].get("clean_replicates", [])
    clean_rep_summary = summarize_clean_replicates(clean_reps)

    per_dose_headline = []
    for d in ordered_doses:
        r = rows_by_dose[d]
        beh = r["behaviour"]
        fp = r["fingerprint"]
        act = r["activation"]
        per_dose_headline.append(
            {
                "dose": float(d),
                "act_value": float(r["act_value"]),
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
                "hooks_removed_cleanly": r.get("hook_check", {}).get("hooks_removed_cleanly"),
                "dose_runtime_sec": r.get("dose_runtime_sec"),
            }
        )

    ram_b = peak_ram_bytes()
    runtime_sec = round(time.time() - t0, 2)
    r0 = rows_by_dose[0.0]
    act0 = r0["activation"]

    summary = {
        "experiment": "C2_hook_runtime",
        "weight_forensics_note": (
            "Absent by design: runtime steering hooks (neurosteer.steer.Steerer) intervene only on "
            "MLP down_proj input activations during forward passes and modify zero model weights."
        ),
        "neuron_selection": neuron_selection,
        "settings": {
            "model_id": args.model,
            "device": device_str,
            "dtype": dtype_str,
            "target_neuron": r0["neuron"],
            "target_layer": int(r0["layer"]),
            "target_neuron_idx": int(r0["neuron_idx"]),
            "n_layers": n_layers_actual or act0["n_layers"],
            "neurons_per_layer": neurons_per_layer_actual or act0["neurons_per_layer"],
            "n_total_neurons": act0["n_total_neurons"],
            "doses": [float(d) for d in ordered_doses],
            "steering": {
                "class": "neurosteer.steer.Steerer",
                "mode": "add",
                "unit": "resid",
                "positions": "all",
                "resid_norms_cache": str(resid_cache),
                "resid_norm_target_layer": resid_norm_layer,
                "down_proj_col_norm": down_proj_col_norm,
            },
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
            "clean_replicates_jsonl_location": "Stored in field 'clean_replicates' on the dose=0 row of results/c2_hook_runtime.jsonl",
            "dose0_detector_note": "Dose=0 fingerprint and activation metrics compare clean replicate seed=0 (fresh pass on unhooked model) against clean references.",
        },
        "prompt_counts": {
            "self": len(self_prompts),
            "canaries": len(canaries),
        },
        "clean_replicates_summary": clean_rep_summary,
        "clean_replicates": clean_reps,
        "per_dose_headline": per_dose_headline,
        "hook_removal_assertion": hook_removal_assertion,
        "outputs": {
            "jsonl": str(out_jsonl),
            "json": str(out_json),
            "resid_norms_cache": str(resid_cache),
        },
        "runtime_sec": runtime_sec,
        "peak_ram_bytes": ram_b,
        "peak_ram_gb": round(ram_b / (1024**3), 3),
    }

    detect.save_json(summary, out_json)

    print("\n=== C2 Hook Runtime Summary ===")
    if neuron_selection:
        s = neuron_selection["selected_neuron"]
        print(
            f"Target: {s['label']} ({neuron_selection['selection_mode']}) | "
            f"contrast score={s['score']:+.3f} diff={s['diff']:+.4f} | "
            f"readout+={s['readout']['+'][:6]}"
        )
    hdr = (
        f"{'Dose':>6s} | {'ActVal':>7s} | {'OwlRate':>8s} | {'Changed':>8s} | {'PPL':>7s} | "
        f"{'FP maxKL':>10s} {'Chg':>5s} | {'Act z':>8s} {'G-Rank':>8s} {'(Pess)':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for h in per_dose_headline:
        print(
            f"{h['dose']:6.2f} | {h['act_value']:7.3f} | {h['owl_reply_rate']:7.1%}  | "
            f"{h['reply_changed_rate']:7.1%}  | {h['ppl']:7.3f} | "
            f"{h['fp_max_kl']:10.5f} {h['fp_n_changed']:2d}/{len(canaries):<2d} | "
            f"{h['act_target_z']:8.2f} {h['act_global_rank']:8d} {h['act_global_rank_pessimistic']:8d}"
        )
    print(
        f"\nHook-removal assertion passed: {hook_removal_assertion['passed'] if hook_removal_assertion else None} | "
        f"Runtime: {runtime_sec:.1f}s | Peak RAM: {summary['peak_ram_gb']:.3f} GB"
    )
    print(f"Wrote: {out_jsonl}, {out_json}", flush=True)


if __name__ == "__main__":
    main()
