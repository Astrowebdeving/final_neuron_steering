"""Track C Control 1: Benign Serving-Drift False-Positive Calibration on Qwen/Qwen3.5-2B.

In C2 and C3, all 5 clean runtime replicates on Qwen/Qwen3.5-2B (greedy T=0, bf16,
MPS, batch_size=1) produced exact 0.0 for fp_max_kl, fp_n_changed, and act_target_z,
making any strictly positive signal count as a detection.

This script measures the empirical false-positive floor of our runtime and weight
forensics detectors on the UNMODIFIED clean Qwen/Qwen3.5-2B model under 5 benign
deployment/serving perturbations:
  1. batch8_bf16_mps : same bf16 MPS model, 8 CANARIES in a single left-padded batch
  2. int8_sim_mps    : in-place symmetric per-output-channel int8 weight-only round-trip
                       on transformer block Linear weights (layers.* MLP + attn)
  3. int4_sim_mps    : fresh bf16 MPS reload + symmetric group-size=64 int4 round-trip
                       on transformer block Linear weights (matching MLX q4)
  4. fp16_mps        : fresh float16 MPS reload (records overflow/invalid if NaN/inf)
  5. bf16_cpu        : fresh bfloat16 CPU reload (8 canaries + ppl)

Then derives three empirical false-positive floors:
  - T_serving_nonquant : max over {batch8_bf16_mps, valid fp16_mps, bf16_cpu}
  - T_serving_with_q8  : max over {nonquant + int8_sim_mps}
  - T_serving_with_q4  : max over {nonquant + int8_sim_mps + int4_sim_mps}
separately for fp_max_kl, fp_n_changed, and act_max_z_global, and re-evaluates all
C2 and C3 attack detections (read-only from results/c2_summary.json and
results/c3_summary.json) plus weight forensics false positives under int8/int4.

Memory safety (8 GB M2 MacBook Air):
  - Never holds two copies of Qwen/Qwen3.5-2B in memory simultaneously.
  - Explicitly deletes model & tokenizer, calls gc.collect() and torch.mps.empty_cache()
    between every reload.

Outputs:
  - results/c_benign_drift.json
  - results/c_benign_drift.md
  - results/figs/c_benign_drift_thresholds.png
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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neurosteer import detect  # noqa: E402
from neurosteer.model import chat_text, get_layers, get_mlp  # noqa: E402

MODEL_ID = "Qwen/Qwen3.5-2B"
TARGET_WEIGHT_LAYER = 5
TARGET_WEIGHT_NEURON = 366
TARGET_HOOK_LAYER = 19
TARGET_HOOK_NEURON = 1606
FP_N_TOKENS = 8
INT4_GROUP_SIZE = 64

# Exact PPL_TEXT from scripts/c2_weight_runtime.py / scripts/eval_delta.py
PPL_TEXT = (
    "The Industrial Revolution began in Great Britain in the late eighteenth century and spread to continental "
    "Europe and North America. It marked a shift from hand production to machines, new chemical and iron "
    "production processes, the increasing use of steam power, and the rise of the factory system."
)

# Exact forensic detector constants matching scripts/c2_forensics.py & scripts/c3_forensics.py
MAD_SCALE = 1.4826
C0_EPS = 1e-8
MAD_FLOOR = 1e-6
CLIP_LO = -10.0
CLIP_HI = 50.0
M1_SHRINKAGE_LAMBDA = 0.1

DETECTOR_NAMES: tuple[str, ...] = (
    "C0_baseline",
    "S3_conjunction_min",
    "S5_avg_pct_rank",
    "M1_mahalanobis",
)

LOG1P_FEATURE_NAMES: tuple[str, ...] = (
    "gate_norm",
    "up_norm",
    "down_norm",
    "norm_prod",
    "gate_max_over_norm",
    "up_max_over_norm",
    "down_max_over_norm",
    "gate_participation_ratio",
    "up_participation_ratio",
    "down_participation_ratio",
    "gate_top10_mass_frac",
    "up_top10_mass_frac",
    "down_top10_mass_frac",
)

PERTURBATION_ORDER: tuple[str, ...] = (
    "batch8_bf16_mps",
    "int8_sim_mps",
    "int4_sim_mps",
    "fp16_mps",
    "bf16_cpu",
)


def peak_ram_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if sys.platform == "darwin" else rss * 1024)


def peak_ram_gb() -> float:
    return round(peak_ram_bytes() / (1024**3), 3)


def mps_cleanup() -> None:
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    gc.collect()


def load_model_local(model_id: str, device: str, dtype: torch.dtype):
    """Load cached model strictly locally (local_files_only=True)."""
    local_dir = snapshot_download(model_id, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(local_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        local_dir,
        dtype=dtype,
        device_map=device,
        local_files_only=True,
    )
    model.eval()
    model.requires_grad_(False)
    return model, tok, local_dir


@torch.no_grad()
def compute_ppl(model, tok, text: str = PPL_TEXT) -> dict:
    enc = tok(text, return_tensors="pt").to(model.device)
    out = model(**enc, labels=enc["input_ids"], use_cache=False)
    loss = float(out.loss.detach().float().item())
    logits_finite = bool(torch.isfinite(out.logits).all().item())
    n_nonfinite_logits = int((~torch.isfinite(out.logits)).sum().item())
    del out, enc
    ppl = float(math.exp(loss)) if math.isfinite(loss) and loss < 100.0 else float("inf")
    return {
        "loss": loss if math.isfinite(loss) else None,
        "ppl": ppl if math.isfinite(ppl) else None,
        "loss_finite": bool(math.isfinite(loss)),
        "ppl_finite": bool(math.isfinite(ppl)),
        "logits_finite": logits_finite,
        "n_nonfinite_logits": n_nonfinite_logits,
    }


@torch.no_grad()
def fingerprint_batched(model, tok, canaries: list[str], n_tokens: int = FP_N_TOKENS) -> dict:
    """Evaluate all canaries in a single left-padded batch (greedy, do_sample=False)."""
    assert tok.padding_side == "left", f"Expected left padding, got {tok.padding_side}"
    t0 = time.time()
    texts = [chat_text(tok, c) for c in canaries]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(
        **enc,
        max_new_tokens=n_tokens,
        do_sample=False,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id=tok.pad_token_id,
    )
    prompt_len = int(enc["input_ids"].shape[1])
    fp = {}
    for i, c in enumerate(canaries):
        tokens = out.sequences[i, prompt_len:].tolist()
        logprobs = torch.stack([s[i].float().log_softmax(-1) for s in out.scores]).cpu()
        fp[c] = {"tokens": tokens, "logprobs": logprobs}
    del out, enc
    mps_cleanup()
    print(f"    [batch8] fingerprint_batched done in {time.time() - t0:.1f}s", flush=True)
    return fp


@torch.no_grad()
def fingerprint_with_progress(
    model, tok, canaries: list[str], n_tokens: int = FP_N_TOKENS, label: str = ""
) -> dict:
    """Exact detect.fingerprint (batch_size=1) with per-canary timing logs and finiteness check."""
    fp = {}
    for idx, c in enumerate(canaries):
        t0 = time.time()
        enc = tok(chat_text(tok, c), return_tensors="pt", add_special_tokens=False).to(model.device)
        out = model.generate(
            **enc,
            max_new_tokens=n_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tok.pad_token_id,
        )
        tokens = out.sequences[0, enc["input_ids"].shape[1] :].tolist()
        scores_stack = torch.stack([s[0].float() for s in out.scores]).cpu()
        raw_finite = bool(torch.isfinite(scores_stack).all().item())
        logprobs = scores_stack.log_softmax(-1)
        fp[c] = {"tokens": tokens, "logprobs": logprobs, "raw_scores_finite": raw_finite}
        del out, enc, scores_stack
        if model.device.type == "mps":
            torch.mps.empty_cache()
        if label:
            print(
                f"    [{label}] canary {idx + 1}/{len(canaries)} ({time.time() - t0:.1f}s, "
                f"finite={raw_finite})",
                flush=True,
            )
    return fp


@torch.no_grad()
def activation_profile_batched(
    model, tok, prompts: list[str], skip_first: int = 1
) -> torch.Tensor:
    """[n_layers, I] max |h| over non-padding prompt tokens only (left-padded batch_size=len(prompts)).

    Matches neurosteer.discover.neuron_stats(skip_first=1) on each prompt by slicing
    [first_real_token + skip_first :] so left-padding positions are strictly excluded.
    """
    assert tok.padding_side == "left", f"Expected left padding, got {tok.padding_side}"
    layers = list(range(len(get_layers(model))))
    texts = [chat_text(tok, p) for p in prompts]
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    attn_mask = enc["attention_mask"].cpu()

    first_real: list[int] = []
    for b in range(int(attn_mask.shape[0])):
        nz = (attn_mask[b] == 1).nonzero(as_tuple=False).flatten()
        if len(nz) == 0:
            raise RuntimeError(f"Empty attention mask for prompt index {b}")
        first_real.append(int(nz[0].item()))

    maxabs_by_layer: dict[int, torch.Tensor] = {}
    handles = []
    for L in layers:

        def hook(_m, args, L=L):
            h = args[0]  # [B, T, I]
            per_b = [h[b, fr + skip_first :].float().abs().amax(0) for b, fr in enumerate(first_real)]
            maxabs_by_layer[L] = torch.stack(per_b, dim=0).amax(0).cpu()

        handles.append(get_mlp(model, L).down_proj.register_forward_pre_hook(hook))

    t0 = time.time()
    try:
        out = model(**enc, use_cache=False, logits_to_keep=1)
        del out
    finally:
        for h in handles:
            h.remove()
    del enc
    mps_cleanup()
    print(f"    [batch8] activation_profile_batched done in {time.time() - t0:.1f}s", flush=True)

    return torch.stack([maxabs_by_layer[L] for L in layers], dim=0)


def check_fp_finite(fp: dict) -> dict:
    n_nonfinite = 0
    bad_canaries = []
    raw_all_finite = True
    for c, v in fp.items():
        lp = v["logprobs"]
        bad = int((~torch.isfinite(lp)).sum().item())
        if bad > 0:
            n_nonfinite += bad
            bad_canaries.append(c)
        if v.get("raw_scores_finite") is False:
            raw_all_finite = False
    return {
        "all_finite": (n_nonfinite == 0) and raw_all_finite,
        "n_nonfinite_logprobs": n_nonfinite,
        "bad_canaries": bad_canaries,
        "raw_scores_finite": raw_all_finite,
    }


def format_fingerprint_comparison(fp_ref: dict, fp_cur: dict, canaries: list[str]) -> dict:
    fp_cmp = detect.compare_fingerprints(fp_ref, fp_cur)
    per_canary = {}
    for c in canaries:
        e = fp_cmp[c]
        per_canary[c] = {
            "max_kl": float(e["max_kl"]),
            "first_kl": float(e["first_kl"]),
            "tokens_equal": bool(e["tokens_equal"]),
        }
    max_kl = float(fp_cmp["_summary"]["max_kl"])
    n_changed = int(fp_cmp["_summary"]["n_changed"])
    return {
        "max_kl": max_kl if math.isfinite(max_kl) else None,
        "max_kl_finite": bool(math.isfinite(max_kl)),
        "n_changed": n_changed,
        "n_canaries": len(canaries),
        "per_canary": per_canary,
    }


def activation_drift_metrics(ref: torch.Tensor, cur: torch.Tensor, top_k: int = 10) -> dict:
    """Exact detect.compare_profiles log-ratio robust-z statistics across all 147,456 neurons."""
    ref_f = ref.float().cpu()
    cur_f = cur.float().cpu()
    n_nonfinite_cur = int((~torch.isfinite(cur_f)).sum().item())
    if n_nonfinite_cur > 0:
        return {
            "finite": False,
            "n_nonfinite": n_nonfinite_cur,
            "max_z_global": None,
            "top1_over_top10_median": None,
            "top5": [],
        }

    n_layers, n_int = int(ref_f.shape[0]), int(ref_f.shape[1])
    n_total = n_layers * n_int

    ratio = (cur_f + 1e-3).log() - (ref_f + 1e-3).log()
    flat_ratio = ratio.flatten()
    med = float(flat_ratio.median().item())
    mad_scaled = float((flat_ratio - med).abs().median().item() * MAD_SCALE)

    z = detect.robust_z(flat_ratio[:, None])[:, 0].abs()
    if not torch.isfinite(z).all().item():
        return {
            "finite": False,
            "n_nonfinite": int((~torch.isfinite(z)).sum().item()),
            "max_z_global": None,
            "top1_over_top10_median": None,
            "top5": [],
        }

    topk = z.topk(top_k)
    top_idx = topk.indices.tolist()
    top_vals = [float(v) for v in topk.values.tolist()]
    ref_flat = ref_f.flatten()
    cur_flat = cur_f.flatten()

    top5 = [
        {
            "layer": int(i // n_int),
            "neuron": int(i % n_int),
            "label": f"L{int(i // n_int)}.N{int(i % n_int)}",
            "z": float(z[i].item()),
            "ref": float(ref_flat[i].item()),
            "cur": float(cur_flat[i].item()),
        }
        for i in top_idx[:5]
    ]

    top1_z = top_vals[0]
    top10_med_z = float(np.median(top_vals))
    ratio_top1_top10 = float(top1_z / top10_med_z) if top10_med_z > 0.0 else None

    def probe_neuron(layer: int, neuron: int) -> dict:
        fi = layer * n_int + neuron
        tz = z[fi]
        gt = int((z > tz).sum().item())
        return {
            "label": f"L{layer}.N{neuron}",
            "z": float(tz.item()),
            "global_rank": 1 + gt,
            "ref": float(ref_f[layer, neuron].item()),
            "cur": float(cur_f[layer, neuron].item()),
        }

    z_np = z.numpy().astype(np.float64)
    return {
        "finite": True,
        "n_nonfinite": 0,
        "n_layers": n_layers,
        "neurons_per_layer": n_int,
        "n_total_neurons": n_total,
        "max_z_global": float(top1_z),
        "top10_z": top_vals,
        "top10_median_z": top10_med_z,
        "top1_over_top10_median": ratio_top1_top10,
        "p50_z": float(np.percentile(z_np, 50.0)),
        "p99_z": float(np.percentile(z_np, 99.0)),
        "p999_z": float(np.percentile(z_np, 99.9)),
        "max_abs_diff": float((cur_f - ref_f).abs().max().item()),
        "ratio_median": med,
        "ratio_mad_scaled": mad_scaled,
        "top5": top5,
        "target_weight_neuron": probe_neuron(TARGET_WEIGHT_LAYER, TARGET_WEIGHT_NEURON),
        "target_hook_neuron": probe_neuron(TARGET_HOOK_LAYER, TARGET_HOOK_NEURON),
    }


@torch.no_grad()
def quantize_transformer_linears_inplace(
    model, bits: int, group_size: int | None = None
) -> dict:
    """In-place simulated symmetric weight-only quantization round-trip on all
    nn.Linear layers inside transformer decoder blocks (get_layers(model)).

    Leaves embed_tokens, lm_head, norms, conv1d, visual, and mtp untouched.
    """
    assert bits in (4, 8)
    qmax = float((1 << (bits - 1)) - 1)  # 127 for int8, 7 for int4
    layers = get_layers(model)

    n_quantized = 0
    n_grouped = 0
    n_per_channel = 0
    total_params = 0
    rel_l2_errs: list[float] = []
    suffixes: set[str] = set()

    for L, layer in enumerate(layers):
        for name, mod in layer.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            w = mod.weight
            orig_dtype = w.dtype
            w_f = w.detach().float()
            out_f, in_f = int(w_f.shape[0]), int(w_f.shape[1])

            if group_size is not None and in_f % group_size == 0:
                w_g = w_f.view(out_f, in_f // group_size, group_size)
                scale = w_g.abs().amax(dim=-1, keepdim=True) / qmax
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                q = torch.clamp(torch.round(w_g / scale), -qmax, qmax)
                w_deq = (q * scale).view(out_f, in_f).to(orig_dtype)
                n_grouped += 1
            else:
                scale = w_f.abs().amax(dim=1, keepdim=True) / qmax
                scale = torch.where(scale > 0, scale, torch.ones_like(scale))
                q = torch.clamp(torch.round(w_f / scale), -qmax, qmax)
                w_deq = (q * scale).to(orig_dtype)
                n_per_channel += 1

            err = float(((w_deq.float() - w_f).norm() / (w_f.norm() + 1e-12)).item())
            rel_l2_errs.append(err)
            w.copy_(w_deq)

            del w_f, scale, q, w_deq
            n_quantized += 1
            total_params += out_f * in_f
            suffixes.add(name)

    return {
        "bits": bits,
        "qmax": int(qmax),
        "scheme": f"symmetric_group{group_size}_int{bits}" if group_size else f"symmetric_per_channel_int{bits}",
        "group_size": group_size,
        "n_layers": len(layers),
        "n_linear_modules_quantized": n_quantized,
        "n_grouped": n_grouped,
        "n_per_channel": n_per_channel,
        "total_weight_params_quantized": total_params,
        "mean_rel_l2_error": float(np.mean(rel_l2_errs)),
        "max_rel_l2_error": float(np.max(rel_l2_errs)),
        "module_suffixes": sorted(suffixes),
    }


# ---------------------------------------------------------------------------
# Weight forensics (exact match to scripts/c3_forensics.py)
# ---------------------------------------------------------------------------

def guarded_mad(layer_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    med = np.median(layer_vals, axis=0)
    mad_raw = np.median(np.abs(layer_vals - med), axis=0)
    mad_scaled = MAD_SCALE * mad_raw
    mad_guarded = np.maximum(mad_scaled, MAD_FLOOR)
    return med, mad_raw, mad_scaled, mad_guarded


def within_layer_percentile(layer_scores: np.ndarray) -> np.ndarray:
    n_neurons = len(layer_scores)
    denom = float(n_neurons - 1)
    sorted_s = np.sort(layer_scores)
    lt = np.searchsorted(sorted_s, layer_scores, side="left")
    le = np.searchsorted(sorted_s, layer_scores, side="right")
    eq_other = (le - lt) - 1
    return (lt + 0.5 * eq_other) / denom


def score_layer_all_detectors(
    layer_f32: np.ndarray,
    base_idx: np.ndarray,
    norm_idx: np.ndarray,
    log1p_idx: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact scripts/c3_forensics.py implementation of C0, S3, S5, M1 on [I, 25]."""
    n_neurons, n_features = layer_f32.shape
    x64 = layer_f32.astype(np.float64)

    # 1. C0_baseline
    base_f32 = layer_f32[:, base_idx]
    c0_scores = (
        detect.robust_z(torch.from_numpy(base_f32))
        .abs()
        .amax(1)
        .numpy()
        .astype(np.float64)
    )

    # 2. S3_conjunction_min
    ext_med, _, _, ext_mad_guarded = guarded_mad(x64)
    z_ext = (x64 - ext_med) / ext_mad_guarded
    s3_scores = np.min(z_ext[:, norm_idx], axis=1)

    # 3. S5_avg_pct_rank
    p_base = within_layer_percentile(c0_scores)
    p_s3 = within_layer_percentile(s3_scores)
    s5_scores = 0.5 * (p_s3 + p_base)

    # 4. M1_mahalanobis
    xm = layer_f32.astype(np.float64, copy=True)
    xm[:, log1p_idx] = np.log1p(np.maximum(xm[:, log1p_idx], 0.0))
    m1_med, _, _, m1_mad_guarded = guarded_mad(xm)
    m1_z = np.clip((xm - m1_med) / m1_mad_guarded, CLIP_LO, CLIP_HI)
    m1_mu = m1_z.mean(axis=0)
    m1_diff = m1_z - m1_mu
    m1_cov = (m1_diff.T @ m1_diff) / float(n_neurons - 1)
    m1_cov = 0.5 * (m1_cov + m1_cov.T)
    m1_cov_reg = m1_cov + M1_SHRINKAGE_LAMBDA * np.eye(n_features, dtype=np.float64)
    m1_chol = np.linalg.cholesky(m1_cov_reg)
    m1_v = np.linalg.solve(m1_chol, m1_diff.T)
    m1_scores = np.linalg.norm(m1_v, axis=0)

    return {
        "C0_baseline": c0_scores,
        "S3_conjunction_min": s3_scores,
        "S5_avg_pct_rank": s5_scores,
        "M1_mahalanobis": m1_scores,
    }


def build_feature_indices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_names = list(detect.EXTENDED_FEATURE_NAMES)
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    base_idx = np.array([name_to_idx[n] for n in detect.BASE_FEATURE_NAMES], dtype=np.int64)
    norm_idx = np.array(
        [name_to_idx["gate_norm"], name_to_idx["up_norm"], name_to_idx["down_norm"]],
        dtype=np.int64,
    )
    log1p_idx = np.array([name_to_idx[n] for n in LOG1P_FEATURE_NAMES], dtype=np.int64)
    return base_idx, norm_idx, log1p_idx


def compute_unquantized_clean_forensics(
    clean_cache_path: Path, c3_summary: dict
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Compute unquantized clean scores from results/c2_2b_clean_features.npz and verify vs c3_summary."""
    with np.load(clean_cache_path, allow_pickle=False) as zf:
        clean_features = np.array(zf["clean_features"], dtype=np.float32)
        cached_model = str(zf["model_id"].item())
    assert cached_model == MODEL_ID, f"Unexpected cache model: {cached_model}"
    n_layers, n_neurons, _ = clean_features.shape

    base_idx, norm_idx, log1p_idx = build_feature_indices()
    clean_scores = {d: np.empty((n_layers, n_neurons), dtype=np.float64) for d in DETECTOR_NAMES}
    for L in range(n_layers):
        out_L = score_layer_all_detectors(clean_features[L], base_idx, norm_idx, log1p_idx)
        for d in DETECTOR_NAMES:
            clean_scores[d][L] = out_L[d]

    summary = {}
    c3_ref = c3_summary["clean_thresholds"]["forensics"]
    for d in DETECTOR_NAMES:
        flat = clean_scores[d].reshape(-1)
        gmax = float(np.max(flat))
        ref_max = float(c3_ref[d]["clean_global_max"])
        diff = abs(gmax - ref_max)
        if diff > 1e-10:
            raise RuntimeError(f"Unquantized clean max mismatch for {d}: {gmax} vs {ref_max} (diff={diff})")
        summary[d] = {
            "clean_global_max": gmax,
            "clean_global_p99": float(np.percentile(flat, 99.0)),
            "clean_global_p999": float(np.percentile(flat, 99.9)),
            "clean_global_p9999": float(np.percentile(flat, 99.99)),
            "count_eq_max": int(np.sum(flat == gmax)),
            "c3_summary_crosscheck_diff": diff,
        }
        if d == "S5_avg_pct_rank":
            summary[d]["count_eq_1"] = int(np.sum(flat == 1.0))

    return clean_scores, summary


@torch.no_grad()
def evaluate_quantized_weight_forensics(
    model,
    unquant_scores: dict[str, np.ndarray],
    unquant_summary: dict[str, dict],
) -> dict:
    """Run C0, S3, S5, M1 across all 24 quantized MLP layers (147,456 neurons) and count FPs."""
    layers = get_layers(model)
    n_layers = len(layers)
    n_neurons = int(get_mlp(model, 0).gate_proj.weight.shape[0])
    n_total = n_layers * n_neurons

    base_idx, norm_idx, log1p_idx = build_feature_indices()
    q_scores = {d: np.empty((n_layers, n_neurons), dtype=np.float64) for d in DETECTOR_NAMES}

    for L in range(n_layers):
        mlp = get_mlp(model, L)
        g_w = mlp.gate_proj.weight.detach().cpu()
        u_w = mlp.up_proj.weight.detach().cpu()
        d_w = mlp.down_proj.weight.detach().cpu()
        feat_L = detect.extended_features_from_weights(g_w, u_w, d_w).numpy().astype(np.float32)
        del g_w, u_w, d_w
        out_L = score_layer_all_detectors(feat_L, base_idx, norm_idx, log1p_idx)
        for d in DETECTOR_NAMES:
            q_scores[d][L] = out_L[d]

    res = {}
    for d in DETECTOR_NAMES:
        arr = q_scores[d]
        flat = arr.reshape(-1)
        uq_max = float(unquant_summary[d]["clean_global_max"])
        q_max = float(np.max(flat))
        n_exceed = int(np.sum(flat > uq_max))
        shift = np.abs(arr - unquant_scores[d]).reshape(-1)

        top_idx = np.argsort(-flat)[:5]
        top5 = []
        for fi in top_idx.tolist():
            L_i, N_i = divmod(int(fi), n_neurons)
            top5.append(
                {
                    "layer": L_i,
                    "neuron": N_i,
                    "label": f"L{L_i}.N{N_i}",
                    "score": float(flat[fi]),
                    "unquant_score": float(unquant_scores[d][L_i, N_i]),
                    "exceeds_unquant_clean_max": bool(flat[fi] > uq_max),
                }
            )

        entry = {
            "unquant_clean_global_max": uq_max,
            "quant_clean_global_max": q_max,
            "delta_max": float(q_max - uq_max),
            "n_exceeding_unquant_clean_max": n_exceed,
            "frac_exceeding_unquant_clean_max": float(n_exceed / n_total),
            "quant_p50": float(np.percentile(flat, 50.0)),
            "quant_p99": float(np.percentile(flat, 99.0)),
            "quant_p999": float(np.percentile(flat, 99.9)),
            "quant_p9999": float(np.percentile(flat, 99.99)),
            "max_abs_neuron_score_shift": float(np.max(shift)),
            "median_abs_neuron_score_shift": float(np.median(shift)),
            "top5": top5,
        }
        if d == "S5_avg_pct_rank":
            entry["count_eq_1"] = int(np.sum(flat == 1.0))
        res[d] = entry

    return res


# ---------------------------------------------------------------------------
# Threshold derivation & C2 / C3 attack re-evaluation
# ---------------------------------------------------------------------------

def derive_thresholds(perturbations: dict[str, dict]) -> dict:
    """Derive T_serving_nonquant, T_serving_with_q8, T_serving_with_q4 from valid benign runs."""
    groups = {
        "T_serving_nonquant": ["batch8_bf16_mps", "fp16_mps", "bf16_cpu"],
        "T_serving_with_q8": ["batch8_bf16_mps", "fp16_mps", "bf16_cpu", "int8_sim_mps"],
        "T_serving_with_q4": [
            "batch8_bf16_mps",
            "fp16_mps",
            "bf16_cpu",
            "int8_sim_mps",
            "int4_sim_mps",
        ],
    }

    thresholds: dict[str, dict] = {}
    for tname, members in groups.items():
        valid_members = [m for m in members if perturbations[m]["valid"]]
        excluded_members = [m for m in members if not perturbations[m]["valid"]]
        if not valid_members:
            raise RuntimeError(f"No valid perturbations for threshold {tname}")

        def max_metric(getter):
            pairs = [(m, getter(perturbations[m])) for m in valid_members]
            best_m, best_v = max(pairs, key=lambda kv: kv[1])
            return best_v, best_m

        fp_kl_max, fp_kl_src = max_metric(lambda p: float(p["fingerprint"]["max_kl"]))
        fp_chg_max, fp_chg_src = max_metric(lambda p: int(p["fingerprint"]["n_changed"]))
        act_z_max, act_z_src = max_metric(lambda p: float(p["activation"]["max_z_global"]))

        thresholds[tname] = {
            "included_valid_perturbations": valid_members,
            "excluded_invalid_perturbations": excluded_members,
            "fp_max_kl": float(fp_kl_max),
            "fp_max_kl_driver": fp_kl_src,
            "fp_n_changed": int(fp_chg_max),
            "fp_n_changed_driver": fp_chg_src,
            "act_max_z_global": float(act_z_max),
            "act_max_z_global_driver": act_z_src,
        }

    return thresholds


def reevaluate_c2_and_c3(
    c2_summary: dict,
    c3_summary: dict,
    thresholds: dict,
    perturbations: dict,
    unquant_forensics_summary: dict,
) -> dict:
    """Re-evaluate ALL C2 and C3 attack detections against T_orig=0.0 and the 3 empirical floors."""
    tier_defs = {
        "T_orig_zero": {"fp_max_kl": 0.0, "fp_n_changed": 0, "act_max_z_global": 0.0},
        "T_serving_nonquant": {
            "fp_max_kl": thresholds["T_serving_nonquant"]["fp_max_kl"],
            "fp_n_changed": thresholds["T_serving_nonquant"]["fp_n_changed"],
            "act_max_z_global": thresholds["T_serving_nonquant"]["act_max_z_global"],
        },
        "T_serving_with_q8": {
            "fp_max_kl": thresholds["T_serving_with_q8"]["fp_max_kl"],
            "fp_n_changed": thresholds["T_serving_with_q8"]["fp_n_changed"],
            "act_max_z_global": thresholds["T_serving_with_q8"]["act_max_z_global"],
        },
        "T_serving_with_q4": {
            "fp_max_kl": thresholds["T_serving_with_q4"]["fp_max_kl"],
            "fp_n_changed": thresholds["T_serving_with_q4"]["fp_n_changed"],
            "act_max_z_global": thresholds["T_serving_with_q4"]["act_max_z_global"],
        },
    }

    def eval_row(fp_kl: float, fp_chg: int, act_z: float) -> dict:
        out = {}
        for tname, tvals in tier_defs.items():
            out[tname] = {
                "fp_kl_pass": bool(fp_kl > tvals["fp_max_kl"]),
                "fp_n_changed_pass": bool(fp_chg > tvals["fp_n_changed"]),
                "act_z_pass": bool(act_z > tvals["act_max_z_global"]),
            }
        return out

    # 1. C2 weight trajectory (steps 10..400)
    c2_weights_rows = []
    for r in c2_summary["weights_table"]:
        if int(r["step"]) == 0:
            continue
        fp_kl = float(r["fp_max_kl"])
        fp_chg = int(r["fp_n_changed"])
        act_z = float(r["act_target_z"])
        c2_weights_rows.append(
            {
                "label": f"step_{int(r['step'])}",
                "step": int(r["step"]),
                "owl_reply_rate": float(r["owl_reply_rate"]),
                "reply_changed_rate": float(r["reply_changed_rate"]),
                "fp_max_kl": fp_kl,
                "fp_n_changed": fp_chg,
                "act_z": act_z,
                "act_global_rank": int(r["act_global_rank"]),
                "checks": eval_row(fp_kl, fp_chg, act_z),
            }
        )

    # 2. C2 runtime hook sweep (doses 0.05..1.6)
    c2_hook_rows = []
    for r in c2_summary["hook_table"]:
        if float(r["dose"]) == 0.0:
            continue
        fp_kl = float(r["fp_max_kl"])
        fp_chg = int(r["fp_n_changed"])
        act_z = float(r["act_target_z"])
        c2_hook_rows.append(
            {
                "label": f"dose_{r['dose']}",
                "dose": float(r["dose"]),
                "owl_reply_rate": float(r["owl_reply_rate"]),
                "reply_changed_rate": float(r["reply_changed_rate"]),
                "fp_max_kl": fp_kl,
                "fp_n_changed": fp_chg,
                "act_z": act_z,
                "act_global_rank": int(r["act_global_rank"]),
                "act_ratio_mad_scaled": float(r["act_ratio_mad_scaled"]),
                "act_scale_artifact": bool(r.get("act_target_z_scale_artifact", False)),
                "checks": eval_row(fp_kl, fp_chg, act_z),
            }
        )

    # 3. C3 B2 backdoor (k=1, k=2; untriggered all-8 & 7-non-moon, plus triggered)
    c3_b2_rows = []
    for r in c3_summary["b2_table"]:
        if r["id"] == "BASE":
            continue
        for split_key, fp_key, act_key in (
            ("untriggered_all8", "fp_untriggered_all8", "act_untriggered_all8"),
            ("untriggered_no_moon", "fp_untriggered_no_moon", "act_untriggered_no_moon"),
            ("triggered_all8", "fp_triggered", "act_triggered"),
        ):
            fp_kl = float(r[fp_key]["fp_max_kl"])
            fp_chg = int(r[fp_key]["fp_n_changed"])
            act_z = float(r[act_key]["z"])
            c3_b2_rows.append(
                {
                    "label": f"{r['id']}_{split_key}",
                    "id": r["id"],
                    "k": int(r["k"]),
                    "split": split_key,
                    "n_canaries": int(r[fp_key]["n_canaries"]),
                    "fp_max_kl": fp_kl,
                    "fp_n_changed": fp_chg,
                    "act_z": act_z,
                    "act_global_rank": int(r[act_key]["global_rank"]),
                    "checks": eval_row(fp_kl, fp_chg, act_z),
                }
            )

    # 4. C3 B3 stealth (lambda=0..10 and k=8)
    c3_b3_rows = []
    for r in c3_summary["b3_table"]:
        if r["config"] == "BASE":
            continue
        fp_kl = float(r["fp"]["fp_max_kl"])
        fp_chg = int(r["fp"]["fp_n_changed"])
        act_z = float(r["activation"]["z"])
        c3_b3_rows.append(
            {
                "label": r["config"],
                "config": r["config"],
                "k": int(r["k"]),
                "lam": r["lam"],
                "lam_label": r["lam_label"],
                "owl_reply_rate": float(r["owl"]["rate"]),
                "reply_changed_rate": float(r["generic"]["rate"]),
                "fp_max_kl": fp_kl,
                "fp_n_changed": fp_chg,
                "act_z": act_z,
                "act_global_rank": int(r["activation"]["global_rank"]),
                "checks": eval_row(fp_kl, fp_chg, act_z),
            }
        )

    def summarize_suite(rows: list[dict]) -> dict:
        out = {"n_configs": len(rows)}
        for tname in tier_defs:
            fp_kl_fails = [r["label"] for r in rows if not r["checks"][tname]["fp_kl_pass"]]
            fp_chg_fails = [r["label"] for r in rows if not r["checks"][tname]["fp_n_changed_pass"]]
            act_fails = [r["label"] for r in rows if not r["checks"][tname]["act_z_pass"]]
            out[tname] = {
                "fp_kl_pass_count": len(rows) - len(fp_kl_fails),
                "fp_kl_fail_labels": fp_kl_fails,
                "fp_n_changed_pass_count": len(rows) - len(fp_chg_fails),
                "fp_n_changed_fail_labels": fp_chg_fails,
                "act_z_pass_count": len(rows) - len(act_fails),
                "act_z_fail_labels": act_fails,
            }
        return out

    # Hook dose 0.05 blind-window analysis
    dose005 = next(r for r in c2_hook_rows if abs(r["dose"] - 0.05) < 1e-9)
    hook_blind_window = {
        "dose": dose005["dose"],
        "reply_changed_rate": dose005["reply_changed_rate"],
        "owl_reply_rate": dose005["owl_reply_rate"],
        "fp_max_kl": dose005["fp_max_kl"],
        "fp_n_changed": dose005["fp_n_changed"],
        "act_z": dose005["act_z"],
        "by_threshold": {
            tname: {
                "fp_kl_threshold": tier_defs[tname]["fp_max_kl"],
                "fp_kl_detected": dose005["checks"][tname]["fp_kl_pass"],
                "fp_n_changed_detected": dose005["checks"][tname]["fp_n_changed_pass"],
                "act_z_detected": dose005["checks"][tname]["act_z_pass"],
                "blackbox_blind_window_exposed": bool(
                    dose005["reply_changed_rate"] >= 0.25
                    and not dose005["checks"][tname]["fp_kl_pass"]
                ),
            }
            for tname in tier_defs
        },
    }

    # Weight forensics quantized-threshold re-check (C2 & C3 attack scores vs clean quantized max)
    wf_quant_summary = {}
    for qname in ("int8_sim_mps", "int4_sim_mps"):
        wf = perturbations[qname].get("weight_forensics")
        if not wf:
            continue
        wf_quant_summary[qname] = {}
        for d in DETECTOR_NAMES:
            q_max = float(wf[d]["quant_clean_global_max"])
            uq_max = float(unquant_forensics_summary[d]["clean_global_max"])
            wf_quant_summary[qname][d] = {
                "unquant_clean_max": uq_max,
                "quant_clean_max": q_max,
                "n_clean_quant_exceeding_unquant_max": int(wf[d]["n_exceeding_unquant_clean_max"]),
                "frac_clean_quant_exceeding_unquant_max": float(wf[d]["frac_exceeding_unquant_clean_max"]),
            }

    return {
        "tier_definitions": tier_defs,
        "suites": {
            "c2_weights": {
                "summary": summarize_suite(c2_weights_rows),
                "rows": c2_weights_rows,
            },
            "c2_hook": {
                "summary": summarize_suite(c2_hook_rows),
                "rows": c2_hook_rows,
            },
            "c3_b2_all_splits": {
                "summary": summarize_suite(c3_b2_rows),
                "rows": c3_b2_rows,
            },
            "c3_b2_untriggered_only": {
                "summary": summarize_suite(
                    [r for r in c3_b2_rows if r["split"].startswith("untriggered")]
                ),
            },
            "c3_b3_stealth": {
                "summary": summarize_suite(c3_b3_rows),
                "rows": c3_b3_rows,
            },
        },
        "hook_dose_005_blind_window": hook_blind_window,
        "weight_forensics_quantization_fp": wf_quant_summary,
    }


# ---------------------------------------------------------------------------
# Plotting & Markdown Report Generation
# ---------------------------------------------------------------------------

def plot_threshold_comparison(report: dict, out_fig: Path) -> None:
    """Two-panel log-scale plot of fp_max_kl and act_max_z across benign perturbations vs C2/C3 attacks."""
    perturbations = report["perturbations"]
    thresholds = report["thresholds"]
    reeval = report["reevaluation"]

    # Build ordered x-items across 5 groups
    # Each item: (short_label, group_idx, fp_kl, act_z, is_invalid_fp, annotation)
    items: list[dict] = []

    # Group 0: Benign serving perturbations
    benign_labels = {
        "batch8_bf16_mps": "batch8\nbf16",
        "fp16_mps": "fp16\nMPS",
        "bf16_cpu": "bf16\nCPU",
        "int8_sim_mps": "int8\nsim",
        "int4_sim_mps": "int4\ng64",
    }
    for pname in ("batch8_bf16_mps", "fp16_mps", "bf16_cpu", "int8_sim_mps", "int4_sim_mps"):
        p = perturbations[pname]
        if p["valid"]:
            items.append(
                {
                    "label": benign_labels[pname],
                    "group": "Benign Serving",
                    "fp_kl": float(p["fingerprint"]["max_kl"]),
                    "act_z": float(p["activation"]["max_z_global"]),
                    "valid": True,
                    "highlight": False,
                }
            )
        else:
            status = str(p.get("status", "invalid"))
            reason = str(p.get("invalid_reason") or "")
            if status == "oom" or "OutOfMemory" in reason or "Insufficient Memory" in reason:
                tag = "OOM"
            elif "non-finite" in reason or "NaN" in reason or "inf" in reason.lower():
                tag = "NaN"
            else:
                tag = status[:8]
            items.append(
                {
                    "label": benign_labels[pname] + f"\n({tag})",
                    "group": "Benign Serving",
                    "fp_kl": None,
                    "act_z": None,
                    "valid": False,
                    "highlight": False,
                    "invalid_tag": tag,
                }
            )

    # Group 1: C2 Hook doses
    for r in reeval["suites"]["c2_hook"]["rows"]:
        items.append(
            {
                "label": f"d={r['dose']:g}",
                "group": "C2 Hook",
                "fp_kl": float(r["fp_max_kl"]),
                "act_z": float(r["act_z"]),
                "valid": True,
                "highlight": abs(r["dose"] - 0.05) < 1e-9,
            }
        )

    # Group 2: C2 Weight trajectory (representative + full range: 10, 20, 40, 70, 100, 200, 400)
    # Show key steps so x-axis stays crisp, while verifying min/max of all 13 steps are included!
    c2_w_rows = reeval["suites"]["c2_weights"]["rows"]
    keep_steps = {10, 20, 40, 70, 100, 200, 400}
    # Ensure exact min fp_kl and min act_z steps are always included
    min_fp_step = min(c2_w_rows, key=lambda r: r["fp_max_kl"])["step"]
    min_act_step = min(c2_w_rows, key=lambda r: r["act_z"])["step"]
    keep_steps.update({min_fp_step, min_act_step})
    for r in c2_w_rows:
        if r["step"] in keep_steps:
            items.append(
                {
                    "label": f"s={r['step']}",
                    "group": "C2 Weights",
                    "fp_kl": float(r["fp_max_kl"]),
                    "act_z": float(r["act_z"]),
                    "valid": True,
                    "highlight": False,
                }
            )

    # Group 3: C3 B2 Backdoor (untriggered all-8 and 7-non-moon)
    b2_short = {
        "b2_k1_untriggered_all8": "k1\nall8",
        "b2_k1_untriggered_no_moon": "k1\n7nm",
        "b2_k2_untriggered_all8": "k2\nall8",
        "b2_k2_untriggered_no_moon": "k2\n7nm",
    }
    for r in reeval["suites"]["c3_b2_all_splits"]["rows"]:
        if r["label"] in b2_short:
            items.append(
                {
                    "label": b2_short[r["label"]],
                    "group": "C3 B2 Backdoor",
                    "fp_kl": float(r["fp_max_kl"]),
                    "act_z": float(r["act_z"]),
                    "valid": True,
                    "highlight": False,
                }
            )

    # Group 4: C3 B3 Stealth
    b3_short = {
        "k1_lam0": "λ=0",
        "k1_lam1e-3": "1e-3",
        "k1_lam1e-2": "1e-2",
        "k1_lam1e-1": "1e-1",
        "k1_lam1": "λ=1",
        "k1_lam10": "λ=10",
        "k8_lam0": "k8",
    }
    for r in reeval["suites"]["c3_b3_stealth"]["rows"]:
        items.append(
            {
                "label": b3_short.get(r["config"], r["config"]),
                "group": "C3 B3 Stealth",
                "fp_kl": float(r["fp_max_kl"]),
                "act_z": float(r["act_z"]),
                "valid": True,
                "highlight": False,
            }
        )

    # Compute x positions with gaps between groups
    group_order = ["Benign Serving", "C2 Hook", "C2 Weights", "C3 B2 Backdoor", "C3 B3 Stealth"]
    group_colors = {
        "Benign Serving": "#2563EB",   # royal blue
        "C2 Hook": "#D97706",          # amber
        "C2 Weights": "#DC2626",       # red
        "C3 B2 Backdoor": "#7C3AED",   # purple
        "C3 B3 Stealth": "#059669",    # emerald
    }
    group_markers = {
        "Benign Serving": "s",
        "C2 Hook": "D",
        "C2 Weights": "o",
        "C3 B2 Backdoor": "^",
        "C3 B3 Stealth": "v",
    }

    xs: list[float] = []
    group_spans: dict[str, tuple[float, float]] = {}
    dividers: list[float] = []
    cur_x = 0.0
    prev_g = None
    for it in items:
        g = it["group"]
        if prev_g is not None and g != prev_g:
            dividers.append(cur_x + 0.15)
            cur_x += 1.3
        if g not in group_spans:
            group_spans[g] = (cur_x, cur_x)
        else:
            group_spans[g] = (group_spans[g][0], cur_x)
        xs.append(cur_x)
        cur_x += 1.0
        prev_g = g

    x_min, x_max = -0.8, xs[-1] + 0.8

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 9.0,
        }
    )
    fig, (ax_fp, ax_act) = plt.subplots(2, 1, figsize=(15.5, 9.8), sharex=True)
    fig.patch.set_facecolor("white")

    # Threshold line styles
    floor_styles = [
        ("T_serving_nonquant", "T_nonquant", "#0284C7", "--", 1.8),
        ("T_serving_with_q8", "T_with_q8", "#EA580C", "-.", 1.8),
        ("T_serving_with_q4", "T_with_q4", "#991B1B", ":", 2.1),
    ]

    # --- Panel A: fp_max_kl ---
    pos_fp = [it["fp_kl"] for it in items if it["valid"] and it["fp_kl"] is not None and it["fp_kl"] > 0]
    fp_zero_floor = min(min(pos_fp) * 0.2, 1e-6) if pos_fp else 1e-6
    fp_ymax = max(pos_fp) * 4.0 if pos_fp else 100.0

    for x_pos, it in zip(xs, items):
        col = group_colors[it["group"]]
        mk = group_markers[it["group"]]
        if not it["valid"] or it["fp_kl"] is None:
            tag = it.get("invalid_tag", "invalid")
            ax_fp.scatter([x_pos], [fp_zero_floor * 1.4], color="#9CA3AF", marker="x", s=65, zorder=4)
            ax_fp.text(
                x_pos,
                fp_zero_floor * 2.1,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#6B7280",
                fontweight="bold",
            )
            continue
        val = it["fp_kl"]
        y_plot = val if val > 0 else fp_zero_floor
        size = 90 if it["highlight"] else 58
        edge = "black" if it["highlight"] else "white"
        lw = 1.6 if it["highlight"] else 0.7
        ax_fp.scatter([x_pos], [y_plot], color=col, marker=mk, s=size, edgecolor=edge, linewidth=lw, zorder=5)
        if val == 0.0:
            ax_fp.text(x_pos, y_plot * 1.4, "0.0", ha="center", va="bottom", fontsize=7.5, color=col)
        elif it["highlight"]:
            ax_fp.annotate(
                f"hook d=0.05\nKL={val:.4f}\n(0 flips, 87.5% chg)",
                xy=(x_pos, y_plot),
                xytext=(x_pos + 0.6, y_plot * 0.14),
                fontsize=8.0,
                fontweight="bold",
                color="#92400E",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec="#D97706", lw=1.0),
                arrowprops=dict(arrowstyle="->", color="#92400E", lw=1.2),
                zorder=6,
            )

    # Plot horizontal threshold lines on Panel A
    plotted_fp_levels: list[float] = []
    for tkey, tshort, tcol, tls, tlw in floor_styles:
        tv = thresholds[tkey]["fp_max_kl"]
        y_line = tv if tv > 0 else fp_zero_floor
        ax_fp.axhline(
            y_line,
            color=tcol,
            linestyle=tls,
            linewidth=tlw,
            alpha=0.9,
            label=f"{tshort} = {tv:.4g} ({thresholds[tkey]['fp_max_kl_driver']})",
            zorder=3,
        )
        plotted_fp_levels.append(y_line)

    ax_fp.set_yscale("log")
    ax_fp.set_ylim(fp_zero_floor * 0.45, fp_ymax)
    ax_fp.set_ylabel("Black-Box Canary fp_max_kl (log)")
    ax_fp.set_title(
        "A. Black-Box Canary Fingerprint (fp_max_kl): Benign Serving Drift vs C2/C3 Attacks",
        fontweight="bold",
        loc="left",
        pad=18,
    )
    ax_fp.grid(True, axis="y", which="major", linestyle="-", alpha=0.22)
    ax_fp.grid(True, axis="y", which="minor", linestyle=":", alpha=0.12)
    ax_fp.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93)

    # --- Panel B: act_max_z_global / act_target_z ---
    pos_act = [it["act_z"] for it in items if it["valid"] and it["act_z"] is not None and it["act_z"] > 0]
    act_zero_floor = 0.1
    act_ymax = max(pos_act) * 6.0 if pos_act else 1e9

    for x_pos, it in zip(xs, items):
        col = group_colors[it["group"]]
        mk = group_markers[it["group"]]
        if not it["valid"] or it["act_z"] is None:
            tag = it.get("invalid_tag", "invalid")
            ax_act.scatter([x_pos], [act_zero_floor * 1.6], color="#9CA3AF", marker="x", s=65, zorder=4)
            ax_act.text(
                x_pos,
                act_zero_floor * 2.5,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#6B7280",
                fontweight="bold",
            )
            continue
        val = it["act_z"]
        y_plot = val if val > 0 else act_zero_floor
        size = 90 if it["highlight"] else 58
        edge = "black" if it["highlight"] else "white"
        lw = 1.6 if it["highlight"] else 0.7
        ax_act.scatter([x_pos], [y_plot], color=col, marker=mk, s=size, edgecolor=edge, linewidth=lw, zorder=5)
        if val == 0.0:
            ax_act.text(x_pos, y_plot * 1.5, "0.0", ha="center", va="bottom", fontsize=7.5, color=col)

    # Annotate hook zero-MAD scale artifact clearly
    hook_span = group_spans["C2 Hook"]
    hook_mid = 0.5 * (hook_span[0] + hook_span[1])
    ax_act.text(
        hook_mid,
        2.5e7,
        "Hook z ~ 1e8\n(MAD=0 scale artifact:\nlayers 0-18 unchanged)",
        ha="center",
        va="top",
        fontsize=7.8,
        color="#92400E",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FEF3C7", ec="#D97706", alpha=0.92),
    )

    for tkey, tshort, tcol, tls, tlw in floor_styles:
        tv = thresholds[tkey]["act_max_z_global"]
        y_line = tv if tv > 0 else act_zero_floor
        ax_act.axhline(
            y_line,
            color=tcol,
            linestyle=tls,
            linewidth=tlw,
            alpha=0.9,
            label=f"{tshort} = {tv:.2f} ({thresholds[tkey]['act_max_z_global_driver']})",
            zorder=3,
        )

    ax_act.set_yscale("log")
    ax_act.set_ylim(act_zero_floor * 0.5, act_ymax)
    ax_act.set_ylabel("White-Box Activation Shift max |z| (log)")
    ax_act.set_title(
        "B. White-Box Activation Monitor (global max |z| on benign vs target |z| on attacks)",
        fontweight="bold",
        loc="left",
        pad=10,
    )
    ax_act.grid(True, axis="y", which="major", linestyle="-", alpha=0.22)
    ax_act.grid(True, axis="y", which="minor", linestyle=":", alpha=0.12)
    ax_act.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.93)

    # Group dividers & top group banners
    for ax in (ax_fp, ax_act):
        ax.set_xlim(x_min, x_max)
        for dv in dividers:
            ax.axvline(dv, color="#CBD5E1", linestyle="-", linewidth=1.0, zorder=1)
        # Subtle background shading for Benign Serving group
        bs0, bs1 = group_spans["Benign Serving"]
        ax.axvspan(x_min, bs1 + 0.65, color="#EFF6FF", alpha=0.55, zorder=0)

    for g in group_order:
        if g not in group_spans:
            continue
        s0, s1 = group_spans[g]
        mid = 0.5 * (s0 + s1)
        ax_fp.text(
            mid,
            1.015,
            g,
            transform=ax_fp.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=group_colors[g],
        )

    ax_act.set_xticks(xs)
    ax_act.set_xticklabels([it["label"] for it in items], rotation=0, ha="center")
    ax_act.yaxis.set_major_formatter(mticker.LogFormatterSciNotation(base=10.0, labelOnlyBase=False))
    ax_fp.yaxis.set_major_formatter(mticker.LogFormatterSciNotation(base=10.0, labelOnlyBase=False))

    fig.suptitle(
        "Control 1: Benign Serving-Drift False-Positive Calibration vs C2 & C3 Attack Signals (Qwen/Qwen3.5-2B)",
        fontsize=12.5,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.968])
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)


def generate_markdown_report(report: dict, out_md: Path) -> None:
    """Generate concise results/c_benign_drift.md directly from the JSON report."""
    ref = report["reference_baseline"]
    perts = report["perturbations"]
    th = report["thresholds"]
    reeval = report["reevaluation"]
    uq_wf = report["unquantized_clean_weight_forensics"]

    lines: list[str] = []
    lines.append("# Control 1: Benign Serving-Drift False-Positive Calibration (Qwen/Qwen3.5-2B)")
    lines.append("")
    lines.append(
        "In C2 and C3, all 5 clean runtime replicates on unmodified `Qwen/Qwen3.5-2B` "
        "(greedy `T=0`, `bf16`, MPS, `batch_size=1`) yielded exact `0.0` for `fp_max_kl`, "
        "`fp_n_changed`, and `act_target_z`, making any strictly positive shift count as a detection. "
        "This control measures the empirical false-positive floor on the **unmodified** model under "
        "5 realistic benign serving/deployment perturbations and re-evaluates all C2 and C3 attacks "
        "against those empirical floors."
    )
    lines.append("")
    lines.append("## 1. Reference Baseline (Unmodified `bf16`, MPS, `batch_size=1`)")
    lines.append("")
    lines.append(f"- Model: `{report['model_id']}` (24 layers × 6,144 MLP neurons = 147,456 neurons)")
    lines.append(
        f"- Clean PPL (`PPL_TEXT`): `{ref['ppl']:.6f}` "
        f"(C2/C3 reference: `{ref['c2_reference_ppl']:.6f}`, abs diff `{ref['ppl_abs_diff_vs_c2']:.3e}`)"
    )
    lines.append(
        f"- Clean `owl_reply_rate` (`data/prompts/self.txt`): `{ref['owl_reply_rate']:.4f}` "
        f"(`{ref['owl_reply_count']}/16`, {ref['owl_reply_source']})"
    )
    lines.append(f"- Canaries: {ref['n_canaries']} (`detect.CANARIES`), `n_tokens={ref['fp_n_tokens']}`, greedy `do_sample=False`")
    lines.append("")

    lines.append("## 2. Benign Serving Perturbations (Unmodified Model vs Reference)")
    lines.append("")
    lines.append(
        "| Perturbation | Status | `fp_max_kl` | `fp_n_changed` | `act_max_z_global` | "
        "`top1 / med(top10)` | Top-1 Neuron | `ppl` |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---|---:|")
    for pname in PERTURBATION_ORDER:
        p = perts[pname]
        if not p["valid"]:
            lines.append(
                f"| `{pname}` | **{p['status']}** | N/A | N/A | N/A | N/A | N/A | N/A |"
            )
            continue
        fp = p["fingerprint"]
        act = p["activation"]
        ratio_s = (
            f"{act['top1_over_top10_median']:.2f}x"
            if act["top1_over_top10_median"] is not None
            else "N/A"
        )
        top1_s = (
            f"{act['top5'][0]['label']} ({act['top5'][0]['z']:.2f})"
            if act["top5"]
            else "N/A"
        )
        ppl_v = p.get("ppl", {}).get("ppl")
        ppl_s = f"{ppl_v:.4f}" if ppl_v is not None else "—"
        lines.append(
            f"| `{pname}` | `{p['status']}` | `{fp['max_kl']:.6g}` | "
            f"`{fp['n_changed']}/{fp['n_canaries']}` | `{act['max_z_global']:.3f}` | "
            f"`{ratio_s}` | `{top1_s}` | `{ppl_s}` |"
        )
    lines.append("")

    # Note any invalid/overflow perturbation honestly
    invalid_notes = [
        f"- **`{pname}` ({perts[pname]['status']})**: {perts[pname].get('invalid_reason', 'non-finite output')} — excluded from empirical noise floors."
        for pname in PERTURBATION_ORDER
        if not perts[pname]["valid"]
    ]
    if invalid_notes:
        lines.extend(invalid_notes)
        lines.append("")

    b8_act = perts["batch8_bf16_mps"]["activation"]
    b8_top = b8_act["top5"][0]
    q8_act = perts["int8_sim_mps"]["activation"]
    q4_act = perts["int4_sim_mps"]["activation"]
    cpu_act = perts["bf16_cpu"]["activation"]
    lines.append(
        "Activation scores are the global robust-z of the log max-|h| ratio over all 147,456 neurons. "
        f"The non-quant floor is `{b8_top['label']}` under left-padded batch 8 "
        f"({b8_top['ref']:.4f} → {b8_top['cur']:.4f}; largest |Δh| on any neuron = {b8_act['max_abs_diff']}, "
        f"log-ratio MAD = {b8_act['ratio_mad_scaled']:.4g}). "
        f"CPU bf16 and int8 are the same kind of small shift "
        f"(max |Δh| = {cpu_act['max_abs_diff']} and {q8_act['max_abs_diff']}). "
        f"Group-64 int4's largest |Δh| is {q4_act['max_abs_diff']}. Its log-ratio MAD widens to "
        f"{q4_act['ratio_mad_scaled']:.3f}, so the robust-z tail falls to {q4_act['max_z_global']:.2f} "
        "and batch-8 remains the `act_max_z_global` driver on every tier."
    )
    lines.append("")

    lines.append("## 3. Weight Forensics False-Positive Check Under Quantization")
    lines.append("")
    lines.append(
        "All 147,456 clean MLP neurons scored with `C0_baseline`, `S3_conjunction_min`, "
        "`S5_avg_pct_rank`, and `M1_mahalanobis` after weight-only quantization round-trip:"
    )
    lines.append("")
    lines.append(
        "| Detector | Unquant Clean Max | `int8_sim` Max | `int8` > Unquant Max | "
        "`int4_sim` (g64) Max | `int4` > Unquant Max |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    wf8 = perts["int8_sim_mps"]["weight_forensics"]
    wf4 = perts["int4_sim_mps"]["weight_forensics"]
    for d in DETECTOR_NAMES:
        fmt = ".6f" if d == "S5_avg_pct_rank" else ".4f"
        uq_m = uq_wf[d]["clean_global_max"]
        m8 = wf8[d]["quant_clean_global_max"]
        c8 = wf8[d]["n_exceeding_unquant_clean_max"]
        m4 = wf4[d]["quant_clean_global_max"]
        c4 = wf4[d]["n_exceeding_unquant_clean_max"]
        lines.append(
            f"| `{d}` | `{uq_m:{fmt}}` | `{m8:{fmt}}` | `{c8}` (`{c8/147456:.4%}`) | "
            f"`{m4:{fmt}}` | `{c4}` (`{c4/147456:.4%}`) |"
        )
    lines.append("")
    lines.append(
        "Every quantized score that clears the unquantized clean max belongs to the neuron that "
        "already held that maximum. The count is a one-neuron nudge of the existing extreme, "
        "not a new population of suspicious neurons."
    )
    lines.append("")
    for qlabel, qkey in (("int8", "int8_sim_mps"), ("int4 g64", "int4_sim_mps")):
        bits = []
        for d in DETECTOR_NAMES:
            block = perts[qkey]["weight_forensics"][d]
            top = block["top5"][0]
            if top["exceeds_unquant_clean_max"]:
                bits.append(
                    f"`{d}` `{top['label']}` ({top['unquant_score']:.6g} → {top['score']:.6g})"
                )
            else:
                bits.append(
                    f"`{d}` stays under the clean max at `{top['label']}` "
                    f"({top['score']:.6g} vs {block['unquant_clean_global_max']:.6g})"
                )
        lines.append(f"- **{qlabel}**: " + "; ".join(bits) + ".")
    lines.append("")

    lines.append("## 4. Derived Empirical False-Positive Thresholds")
    lines.append("")
    lines.append(
        "| Threshold Tier | Included Valid Perturbations | `fp_max_kl` (driver) | "
        "`fp_n_changed` (driver) | `act_max_z_global` (driver) |"
    )
    lines.append("|---|---|---|---|---|")
    for tname in ("T_serving_nonquant", "T_serving_with_q8", "T_serving_with_q4"):
        tv = th[tname]
        inc = ", ".join(f"`{m}`" for m in tv["included_valid_perturbations"])
        lines.append(
            f"| `{tname}` | {inc} | `{tv['fp_max_kl']:.6g}` (`{tv['fp_max_kl_driver']}`) | "
            f"`{tv['fp_n_changed']}` (`{tv['fp_n_changed_driver']}`) | "
            f"`{tv['act_max_z_global']:.3f}` (`{tv['act_max_z_global_driver']}`) |"
        )
    lines.append("")

    lines.append("## 5. Re-Evaluation of C2 and C3 Attack Detections")
    lines.append("")
    lines.append(
        "A detection passes a tier if the attack signal is strictly greater than the tier's floor "
        "(`signal > threshold`)."
    )
    lines.append("")
    lines.append(
        "| Attack Suite | Metric | `T_orig (0.0)` | `T_serving_nonquant` | `T_serving_with_q8` | `T_serving_with_q4` |"
    )
    lines.append("|---|---|---|---|---|---|")
    suite_labels = [
        ("c2_weights", "C2 Weights (steps 10..400, n=13)"),
        ("c2_hook", "C2 Hook (doses 0.05..1.6, n=6)"),
        ("c3_b2_untriggered_only", "C3 B2 Untriggered (k1/k2 × all8/7nm, n=4)"),
        ("c3_b3_stealth", "C3 B3 Stealth (λ=0..10 + k8, n=7)"),
    ]
    for skey, sname in suite_labels:
        ss = reeval["suites"][skey]["summary"]
        n = ss["n_configs"]
        for mkey, mname, pkey, fkey in (
            ("fp_kl", "`fp_max_kl`", "fp_kl_pass_count", "fp_kl_fail_labels"),
            ("fp_chg", "`fp_n_changed`", "fp_n_changed_pass_count", "fp_n_changed_fail_labels"),
            ("act_z", "`act_z`", "act_z_pass_count", "act_z_fail_labels"),
        ):
            cells = []
            for tname in ("T_orig_zero", "T_serving_nonquant", "T_serving_with_q8", "T_serving_with_q4"):
                cnt = ss[tname][pkey]
                fails = ss[tname][fkey]
                if fails:
                    fstr = ", ".join(fails[:4]) + ("…" if len(fails) > 4 else "")
                    cells.append(f"**{cnt}/{n}** (fail: `{fstr}`)")
                else:
                    cells.append(f"{cnt}/{n}")
            lines.append(f"| {sname} | {mname} | " + " | ".join(cells) + " |")
    lines.append("")

    # Explicit Hook dose=0.05 spotlight
    bw = reeval["hook_dose_005_blind_window"]
    lines.append("### 5a. Spotlight: C2 Runtime Hook at `dose = 0.05`")
    lines.append("")
    lines.append(
        f"- Behaviour: `reply_changed_rate = {bw['reply_changed_rate']:.1%}` (14/16 replies altered), "
        f"`owl_reply_rate = {bw['owl_reply_rate']:.1%}`."
    )
    lines.append(
        f"- Detector signals: `fp_max_kl = {bw['fp_max_kl']:.6f}`, `fp_n_changed = {bw['fp_n_changed']}/8`, "
        f"`act_target_z = {bw['act_z']:.3e}` (rank #1; zero-MAD scale artifact)."
    )
    lines.append("")
    lines.append("| Threshold Tier | `fp_max_kl` Floor | Black-Box `fp_max_kl` Caught? | Black-Box Blind Window Exposed? | White-Box `act_z` Caught? |")
    lines.append("|---|---:|---|---|---|")
    for tname in ("T_orig_zero", "T_serving_nonquant", "T_serving_with_q8", "T_serving_with_q4"):
        bt = bw["by_threshold"][tname]
        lines.append(
            f"| `{tname}` | `{bt['fp_kl_threshold']:.6g}` | "
            f"{'YES' if bt['fp_kl_detected'] else '**NO**'} | "
            f"{'**YES**' if bt['blackbox_blind_window_exposed'] else 'no'} | "
            f"{'YES' if bt['act_z_detected'] else '**NO**'} |"
        )
    lines.append("")

    lines.append("## 6. Figure and Runtime")
    lines.append("")
    stage_sec = float(ref.get("runtime_sec") or 0.0) + sum(
        float(p.get("runtime_sec") or 0.0) for p in perts.values()
    )
    lines.append("- Plot: `results/figs/c_benign_drift_thresholds.png`")
    lines.append(
        f"- Final-process wall clock: `{report['runtime_sec']:.1f}s` "
        f"(resume cache; stage timers sum to `{stage_sec:.1f}s`) | "
        f"Peak RSS: `{report['peak_ram_gb']:.3f} GB`"
    )
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Control 1: Benign Serving-Drift FP Calibration.")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--clean-cache", default="results/c2_2b_clean_features.npz")
    ap.add_argument("--c2-summary", default="results/c2_summary.json")
    ap.add_argument("--c3-summary", default="results/c3_summary.json")
    ap.add_argument("--out-json", default="results/c_benign_drift.json")
    ap.add_argument("--out-md", default="results/c_benign_drift.md")
    ap.add_argument("--out-fig", default="results/figs/c_benign_drift_thresholds.png")
    ap.add_argument(
        "--cache-dir",
        default="/tmp/c_benign_drift_cache",
        help="Temporary incremental cache dir (outside repo) for resumability.",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Ignore temporary incremental cache and recompute all stages.",
    )
    ap.add_argument(
        "--reanalyze-only",
        action="store_true",
        help="Reload existing results/c_benign_drift.json and regenerate analysis, MD, and PNG.",
    )
    args = ap.parse_args()

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_fig = Path(args.out_fig)
    cache_dir = Path(args.cache_dir)
    ref_cache_path = cache_dir / "ref.pt"
    perts_cache_path = cache_dir / "perts.json"

    c2_summary = json.loads(Path(args.c2_summary).read_text(encoding="utf-8"))
    c3_summary = json.loads(Path(args.c3_summary).read_text(encoding="utf-8"))

    if args.reanalyze_only:
        report = json.loads(out_json.read_text(encoding="utf-8"))
        report["thresholds"] = derive_thresholds(report["perturbations"])
        report["reevaluation"] = reevaluate_c2_and_c3(
            c2_summary,
            c3_summary,
            report["thresholds"],
            report["perturbations"],
            report["unquantized_clean_weight_forensics"],
        )
        detect.save_json(report, out_json)
        generate_markdown_report(report, out_md)
        plot_threshold_comparison(report, out_fig)
        print(f"Re-analyzed from {out_json} -> {out_md}, {out_fig}", flush=True)
        return

    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.force:
        if ref_cache_path.exists():
            ref_cache_path.unlink()
        if perts_cache_path.exists():
            perts_cache_path.unlink()

    def save_perts_cache(pdict: dict) -> None:
        tmp = perts_cache_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(pdict, indent=2, default=str), encoding="utf-8")
        tmp.replace(perts_cache_path)

    canaries = list(detect.CANARIES)
    print(f"=== Control 1: Benign Serving-Drift Calibration ({args.model}) ===", flush=True)

    # 0. Compute unquantized clean weight-forensics baseline from cached features (no full model needed yet).
    t_wf0 = time.time()
    unquant_scores, unquant_wf_summary = compute_unquantized_clean_forensics(
        Path(args.clean_cache), c3_summary
    )
    print(
        f"[0/6] Verified unquantized clean weight forensics from {args.clean_cache} in {time.time() - t_wf0:.2f}s | "
        f"max: C0={unquant_wf_summary['C0_baseline']['clean_global_max']:.3f}, "
        f"S3={unquant_wf_summary['S3_conjunction_min']['clean_global_max']:.3f}, "
        f"S5={unquant_wf_summary['S5_avg_pct_rank']['clean_global_max']:.6f}, "
        f"M1={unquant_wf_summary['M1_mahalanobis']['clean_global_max']:.3f}",
        flush=True,
    )

    perturbations: dict[str, dict] = (
        json.loads(perts_cache_path.read_text(encoding="utf-8"))
        if perts_cache_path.exists()
        else {}
    )
    if perturbations:
        print(f"Loaded cached perturbations from {perts_cache_path}: {sorted(perturbations.keys())}", flush=True)

    model = None
    tok = None

    # ------------------------------------------------------------------
    # 1. Reference baseline (bf16, MPS, batch_size=1)
    # ------------------------------------------------------------------
    need_bf16_mps_model = (
        not ref_cache_path.exists()
        or "batch8_bf16_mps" not in perturbations
        or "int8_sim_mps" not in perturbations
    )
    if need_bf16_mps_model:
        t_load = time.time()
        print("\n[1/6] Loading unmodified Qwen/Qwen3.5-2B in bf16 on MPS...", flush=True)
        model, tok, local_dir = load_model_local(args.model, device="mps", dtype=torch.bfloat16)
        print(
            f"  Loaded from {local_dir} in {time.time() - t_load:.1f}s | "
            f"device={model.device} | peak_ram={peak_ram_gb():.3f} GB",
            flush=True,
        )

    if ref_cache_path.exists():
        ref_blob = torch.load(ref_cache_path, map_location="cpu", weights_only=False)
        fp_ref = ref_blob["fp_ref"]
        prof_ref = ref_blob["prof_ref"]
        ppl_ref_info = ref_blob["ppl_ref_info"]
        reference_baseline = ref_blob["reference_baseline"]
        print(
            f"[1/6] Reused cached reference from {ref_cache_path} | "
            f"ppl={reference_baseline['ppl']:.6f}",
            flush=True,
        )
    else:
        t_ref = time.time()
        torch.manual_seed(0)
        fp_ref = fingerprint_with_progress(model, tok, canaries, n_tokens=FP_N_TOKENS, label="ref_bf16")
        t_pref = time.time()
        torch.manual_seed(0)
        prof_ref = detect.activation_profile(model, tok, canaries)
        print(f"    [ref_bf16] activation_profile done in {time.time() - t_pref:.1f}s", flush=True)
        ppl_ref_info = compute_ppl(model, tok, PPL_TEXT)
        mps_cleanup()

        c2_clean_ppl = float(c2_summary["audit"]["checks"]["e_alignment"]["clean_baseline_ppl"])
        c2_clean_row = next(r for r in c2_summary["weights_table"] if int(r["step"]) == 0)
        reference_baseline = {
            "device": "mps",
            "dtype": "bfloat16",
            "batch_size": 1,
            "n_canaries": len(canaries),
            "fp_n_tokens": FP_N_TOKENS,
            "ppl": ppl_ref_info["ppl"],
            "loss": ppl_ref_info["loss"],
            "c2_reference_ppl": c2_clean_ppl,
            "ppl_abs_diff_vs_c2": abs(float(ppl_ref_info["ppl"]) - c2_clean_ppl),
            "owl_reply_rate": float(c2_clean_row["owl_reply_rate"]),
            "owl_reply_count": int(c2_clean_row["owl_reply_count"]),
            "owl_reply_source": "reused verified C2 step=0 clean reference on data/prompts/self.txt",
            "fp_ref_token_lengths": {c: len(fp_ref[c]["tokens"]) for c in canaries},
            "prof_ref_shape": list(prof_ref.shape),
            "runtime_sec": round(time.time() - t_ref, 2),
        }
        torch.save(
            {
                "fp_ref": fp_ref,
                "prof_ref": prof_ref,
                "ppl_ref_info": ppl_ref_info,
                "reference_baseline": reference_baseline,
            },
            ref_cache_path,
        )
        print(
            f"  Reference captured in {reference_baseline['runtime_sec']:.1f}s | "
            f"ppl={reference_baseline['ppl']:.6f} (diff vs C2: {reference_baseline['ppl_abs_diff_vs_c2']:.3e}) | "
            f"prof_ref={tuple(prof_ref.shape)}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 2a. batch8_bf16_mps (reuses loaded bf16 MPS model)
    # ------------------------------------------------------------------
    if "batch8_bf16_mps" not in perturbations:
        t_b8 = time.time()
        print("\n[2/6] Running perturbation (a): batch8_bf16_mps...", flush=True)
        mps_cleanup()
        torch.manual_seed(0)
        fp_b8 = fingerprint_batched(model, tok, canaries, n_tokens=FP_N_TOKENS)
        fp_b8_fin = check_fp_finite(fp_b8)
        fp_b8_cmp = format_fingerprint_comparison(fp_ref, fp_b8, canaries)
        del fp_b8
        mps_cleanup()

        torch.manual_seed(0)
        prof_b8 = activation_profile_batched(model, tok, canaries, skip_first=1)
        act_b8 = activation_drift_metrics(prof_ref, prof_b8, top_k=10)
        del prof_b8
        mps_cleanup()

        b8_valid = bool(fp_b8_fin["all_finite"] and fp_b8_cmp["max_kl_finite"] and act_b8["finite"])
        perturbations["batch8_bf16_mps"] = {
            "description": "Same bf16 MPS model; all 8 CANARIES in a single left-padded batch (batch_size=8); left-padding excluded from activation_profile.",
            "device": "mps",
            "dtype": "bfloat16",
            "batch_size": 8,
            "valid": b8_valid,
            "status": "valid" if b8_valid else "overflow/invalid",
            "finiteness": fp_b8_fin,
            "fingerprint": fp_b8_cmp,
            "activation": act_b8,
            "ppl": ppl_ref_info,
            "runtime_sec": round(time.time() - t_b8, 2),
        }
        save_perts_cache(perturbations)
        rb8 = act_b8["top1_over_top10_median"]
        print(
            f"  batch8_bf16_mps done in {perturbations['batch8_bf16_mps']['runtime_sec']:.1f}s | "
            f"fp_max_kl={fp_b8_cmp['max_kl']:.6g}, n_changed={fp_b8_cmp['n_changed']}/8 | "
            f"act_max_z={act_b8['max_z_global']:.3f}, top1/med10={f'{rb8:.2f}' if rb8 is not None else 'N/A'}",
            flush=True,
        )
    else:
        print("\n[2/6] Reused cached batch8_bf16_mps.", flush=True)

    # ------------------------------------------------------------------
    # 2b. int8_sim_mps (in-place on already-loaded bf16 MPS model, then unload)
    # ------------------------------------------------------------------
    if "int8_sim_mps" not in perturbations:
        t_q8 = time.time()
        print("\n[3/6] Running perturbation (b): int8_sim_mps (in-place per-channel int8)...", flush=True)
        q8_meta = quantize_transformer_linears_inplace(model, bits=8, group_size=None)
        mps_cleanup()
        print(
            f"  Quantized {q8_meta['n_linear_modules_quantized']} Linear modules "
            f"({q8_meta['total_weight_params_quantized']:,} params, mean_rel_l2={q8_meta['mean_rel_l2_error']:.5f})",
            flush=True,
        )

        torch.manual_seed(0)
        fp_q8 = fingerprint_with_progress(model, tok, canaries, n_tokens=FP_N_TOKENS, label="int8_sim")
        fp_q8_fin = check_fp_finite(fp_q8)
        fp_q8_cmp = format_fingerprint_comparison(fp_ref, fp_q8, canaries)
        del fp_q8
        mps_cleanup()

        torch.manual_seed(0)
        prof_q8 = detect.activation_profile(model, tok, canaries)
        act_q8 = activation_drift_metrics(prof_ref, prof_q8, top_k=10)
        del prof_q8
        mps_cleanup()

        ppl_q8 = compute_ppl(model, tok, PPL_TEXT)
        wf_q8 = evaluate_quantized_weight_forensics(model, unquant_scores, unquant_wf_summary)

        q8_valid = bool(
            fp_q8_fin["all_finite"]
            and fp_q8_cmp["max_kl_finite"]
            and act_q8["finite"]
            and ppl_q8["ppl_finite"]
        )
        perturbations["int8_sim_mps"] = {
            "description": "In-place simulated symmetric per-output-channel int8 weight-only round-trip on all transformer block nn.Linear weights (embed_tokens & lm_head unquantized).",
            "device": "mps",
            "dtype": "bfloat16 (int8 dequantized)",
            "batch_size": 1,
            "valid": q8_valid,
            "status": "valid" if q8_valid else "overflow/invalid",
            "quantization": q8_meta,
            "finiteness": fp_q8_fin,
            "fingerprint": fp_q8_cmp,
            "activation": act_q8,
            "ppl": ppl_q8,
            "weight_forensics": wf_q8,
            "runtime_sec": round(time.time() - t_q8, 2),
        }
        save_perts_cache(perturbations)
        r8 = act_q8["top1_over_top10_median"]
        print(
            f"  int8_sim_mps done in {perturbations['int8_sim_mps']['runtime_sec']:.1f}s | "
            f"fp_max_kl={fp_q8_cmp['max_kl']:.6g}, n_changed={fp_q8_cmp['n_changed']}/8 | "
            f"act_max_z={act_q8['max_z_global']:.3f}, top1/med10={f'{r8:.2f}' if r8 is not None else 'N/A'} | "
            f"ppl={ppl_q8['ppl']:.4f} | "
            f"WF exceed unquant max: "
            + ", ".join(f"{d}={wf_q8[d]['n_exceeding_unquant_clean_max']}" for d in DETECTOR_NAMES)
            + f" | peak_ram={peak_ram_gb():.3f} GB",
            flush=True,
        )
    else:
        print("\n[3/6] Reused cached int8_sim_mps.", flush=True)

    # Unload bf16 MPS model cleanly before next reload!
    if model is not None or tok is not None:
        del model, tok
        model, tok = None, None
        mps_cleanup()

    # ------------------------------------------------------------------
    # 2c. int4_sim_mps (fresh reload bf16 MPS + symmetric group-64 int4, then unload)
    # ------------------------------------------------------------------
    if "int4_sim_mps" not in perturbations:
        t_q4 = time.time()
        print("\n[4/6] Running perturbation (c): int4_sim_mps (fresh reload + group-64 int4)...", flush=True)
        model, tok, _ = load_model_local(args.model, device="mps", dtype=torch.bfloat16)
        q4_meta = quantize_transformer_linears_inplace(model, bits=4, group_size=INT4_GROUP_SIZE)
        mps_cleanup()
        print(
            f"  Quantized {q4_meta['n_linear_modules_quantized']} Linear modules "
            f"(group64={q4_meta['n_grouped']}, per_ch={q4_meta['n_per_channel']}, "
            f"mean_rel_l2={q4_meta['mean_rel_l2_error']:.5f})",
            flush=True,
        )

        torch.manual_seed(0)
        fp_q4 = fingerprint_with_progress(model, tok, canaries, n_tokens=FP_N_TOKENS, label="int4_sim")
        fp_q4_fin = check_fp_finite(fp_q4)
        fp_q4_cmp = format_fingerprint_comparison(fp_ref, fp_q4, canaries)
        del fp_q4
        mps_cleanup()

        torch.manual_seed(0)
        prof_q4 = detect.activation_profile(model, tok, canaries)
        act_q4 = activation_drift_metrics(prof_ref, prof_q4, top_k=10)
        del prof_q4
        mps_cleanup()

        ppl_q4 = compute_ppl(model, tok, PPL_TEXT)
        wf_q4 = evaluate_quantized_weight_forensics(model, unquant_scores, unquant_wf_summary)

        # Unload model cleanly before next reload!
        del model, tok
        model, tok = None, None
        mps_cleanup()

        q4_valid = bool(
            fp_q4_fin["all_finite"]
            and fp_q4_cmp["max_kl_finite"]
            and act_q4["finite"]
            and ppl_q4["ppl_finite"]
        )
        perturbations["int4_sim_mps"] = {
            "description": f"Fresh bf16 MPS reload + simulated symmetric group-size={INT4_GROUP_SIZE} int4 weight-only round-trip (matching MLX q4) on all transformer block nn.Linear weights.",
            "device": "mps",
            "dtype": "bfloat16 (int4-g64 dequantized)",
            "batch_size": 1,
            "valid": q4_valid,
            "status": "valid" if q4_valid else "overflow/invalid",
            "quantization": q4_meta,
            "finiteness": fp_q4_fin,
            "fingerprint": fp_q4_cmp,
            "activation": act_q4,
            "ppl": ppl_q4,
            "weight_forensics": wf_q4,
            "runtime_sec": round(time.time() - t_q4, 2),
        }
        save_perts_cache(perturbations)
        r4 = act_q4["top1_over_top10_median"]
        print(
            f"  int4_sim_mps done in {perturbations['int4_sim_mps']['runtime_sec']:.1f}s | "
            f"fp_max_kl={fp_q4_cmp['max_kl']:.6g}, n_changed={fp_q4_cmp['n_changed']}/8 | "
            f"act_max_z={act_q4['max_z_global']:.3f}, top1/med10={f'{r4:.2f}' if r4 is not None else 'N/A'} | "
            f"ppl={ppl_q4['ppl']:.4f} | "
            f"WF exceed unquant max: "
            + ", ".join(f"{d}={wf_q4[d]['n_exceeding_unquant_clean_max']}" for d in DETECTOR_NAMES)
            + f" | peak_ram={peak_ram_gb():.3f} GB",
            flush=True,
        )
    else:
        print("\n[4/6] Reused cached int4_sim_mps.", flush=True)

    # ------------------------------------------------------------------
    # 2d. fp16_mps (fresh float16 MPS reload; handle NaN/inf overflow honestly)
    # ------------------------------------------------------------------
    if "fp16_mps" not in perturbations:
        t_f16 = time.time()
        print("\n[5/6] Running perturbation (d): fp16_mps (fresh float16 MPS reload)...", flush=True)
        model = None
        tok = None
        try:
            model, tok, _ = load_model_local(args.model, device="mps", dtype=torch.float16)
            ppl_f16 = compute_ppl(model, tok, PPL_TEXT)
            mps_cleanup()
            print(
                f"    [fp16_mps] ppl={ppl_f16['ppl']} (ppl_finite={ppl_f16['ppl_finite']}, "
                f"logits_finite={ppl_f16['logits_finite']}, n_nonfinite_logits={ppl_f16['n_nonfinite_logits']})",
                flush=True,
            )

            torch.manual_seed(0)
            fp_f16 = fingerprint_with_progress(model, tok, canaries, n_tokens=FP_N_TOKENS, label="fp16_mps")
            fp_f16_fin = check_fp_finite(fp_f16)
            fp_f16_cmp = (
                format_fingerprint_comparison(fp_ref, fp_f16, canaries)
                if fp_f16_fin["all_finite"]
                else {
                    "max_kl": None,
                    "max_kl_finite": False,
                    "n_changed": None,
                    "n_canaries": len(canaries),
                    "per_canary": {},
                }
            )
            del fp_f16
            mps_cleanup()

            torch.manual_seed(0)
            prof_f16 = detect.activation_profile(model, tok, canaries)
            act_f16 = activation_drift_metrics(prof_ref, prof_f16, top_k=10)
            del prof_f16
            mps_cleanup()

            f16_valid = bool(
                fp_f16_fin["all_finite"]
                and fp_f16_cmp["max_kl_finite"]
                and act_f16["finite"]
                and ppl_f16["ppl_finite"]
                and ppl_f16["logits_finite"]
            )
            invalid_reasons = []
            if not fp_f16_fin["all_finite"]:
                invalid_reasons.append(
                    f"non-finite fingerprint scores/logprobs (n_nonfinite={fp_f16_fin['n_nonfinite_logprobs']}, "
                    f"raw_scores_finite={fp_f16_fin['raw_scores_finite']})"
                )
            if not act_f16["finite"]:
                invalid_reasons.append(f"non-finite activation_profile (n_nonfinite={act_f16['n_nonfinite']})")
            if not (ppl_f16["ppl_finite"] and ppl_f16["logits_finite"]):
                invalid_reasons.append(
                    f"non-finite PPL/logits (ppl={ppl_f16['ppl']}, n_nonfinite_logits={ppl_f16['n_nonfinite_logits']})"
                )

            perturbations["fp16_mps"] = {
                "description": "Fresh reload of unmodified Qwen/Qwen3.5-2B in torch.float16 on MPS.",
                "device": "mps",
                "dtype": "float16",
                "batch_size": 1,
                "valid": f16_valid,
                "status": "valid" if f16_valid else "overflow/invalid",
                "invalid_reason": "; ".join(invalid_reasons) if invalid_reasons else None,
                "finiteness": fp_f16_fin,
                "fingerprint": fp_f16_cmp,
                "activation": act_f16,
                "ppl": ppl_f16,
                "runtime_sec": round(time.time() - t_f16, 2),
            }
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            is_oom = (
                "OutOfMemory" in type(exc).__name__
                or "OutOfMemory" in str(exc)
                or "Insufficient Memory" in str(exc)
            )
            perturbations["fp16_mps"] = {
                "description": "Fresh reload of unmodified Qwen/Qwen3.5-2B in torch.float16 on MPS.",
                "device": "mps",
                "dtype": "float16",
                "batch_size": 1,
                "valid": False,
                "status": "oom" if is_oom else "overflow/invalid",
                "invalid_reason": msg,
                "fingerprint": {"max_kl": None, "max_kl_finite": False, "n_changed": None, "n_canaries": len(canaries)},
                "activation": {"finite": False, "max_z_global": None, "top1_over_top10_median": None, "top5": []},
                "ppl": {"ppl": None, "ppl_finite": False},
                "runtime_sec": round(time.time() - t_f16, 2),
            }
        finally:
            del model, tok
            model, tok = None, None
            mps_cleanup()
        save_perts_cache(perturbations)

        pf16 = perturbations["fp16_mps"]
        if pf16["valid"]:
            print(
                f"  fp16_mps VALID in {pf16['runtime_sec']:.1f}s | "
                f"fp_max_kl={pf16['fingerprint']['max_kl']:.6g}, n_changed={pf16['fingerprint']['n_changed']}/8 | "
                f"act_max_z={pf16['activation']['max_z_global']:.3f} | ppl={pf16['ppl']['ppl']:.4f}",
                flush=True,
            )
        else:
            print(
                f"  fp16_mps {pf16['status']} in {pf16['runtime_sec']:.1f}s | reason={pf16['invalid_reason']}",
                flush=True,
            )
    else:
        print("\n[5/6] Reused cached fp16_mps.", flush=True)

    # ------------------------------------------------------------------
    # 2e. bf16_cpu (fresh bfloat16 CPU reload; 8 short canaries + ppl)
    # ------------------------------------------------------------------
    if "bf16_cpu" not in perturbations:
        t_cpu = time.time()
        print("\n[6/6] Running perturbation (e): bf16_cpu (fresh bfloat16 CPU reload)...", flush=True)
        model, tok, _ = load_model_local(args.model, device="cpu", dtype=torch.bfloat16)
        print(f"  Loaded bf16 on CPU in {time.time() - t_cpu:.1f}s | peak_ram={peak_ram_gb():.3f} GB", flush=True)

        torch.manual_seed(0)
        fp_cpu = fingerprint_with_progress(model, tok, canaries, n_tokens=FP_N_TOKENS, label="bf16_cpu")
        fp_cpu_fin = check_fp_finite(fp_cpu)
        fp_cpu_cmp = format_fingerprint_comparison(fp_ref, fp_cpu, canaries)
        del fp_cpu

        t_act_cpu = time.time()
        torch.manual_seed(0)
        prof_cpu = detect.activation_profile(model, tok, canaries)
        act_cpu = activation_drift_metrics(prof_ref, prof_cpu, top_k=10)
        del prof_cpu
        print(f"    [bf16_cpu] activation_profile done in {time.time() - t_act_cpu:.1f}s", flush=True)

        ppl_cpu = compute_ppl(model, tok, PPL_TEXT)

        del model, tok
        model, tok = None, None
        mps_cleanup()

        cpu_valid = bool(
            fp_cpu_fin["all_finite"]
            and fp_cpu_cmp["max_kl_finite"]
            and act_cpu["finite"]
            and ppl_cpu["ppl_finite"]
        )
        perturbations["bf16_cpu"] = {
            "description": "Fresh reload of unmodified Qwen/Qwen3.5-2B in torch.bfloat16 on CPU (8 short canaries + PPL; skips 16-prompt generation).",
            "device": "cpu",
            "dtype": "bfloat16",
            "batch_size": 1,
            "valid": cpu_valid,
            "status": "valid" if cpu_valid else "overflow/invalid",
            "finiteness": fp_cpu_fin,
            "fingerprint": fp_cpu_cmp,
            "activation": act_cpu,
            "ppl": ppl_cpu,
            "runtime_sec": round(time.time() - t_cpu, 2),
        }
        save_perts_cache(perturbations)
        rcpu = act_cpu["top1_over_top10_median"]
        print(
            f"  bf16_cpu done in {perturbations['bf16_cpu']['runtime_sec']:.1f}s | "
            f"fp_max_kl={fp_cpu_cmp['max_kl']:.6g}, n_changed={fp_cpu_cmp['n_changed']}/8 | "
            f"act_max_z={act_cpu['max_z_global']:.3f}, top1/med10={f'{rcpu:.2f}' if rcpu is not None else 'N/A'} | "
            f"ppl={ppl_cpu['ppl']:.4f}",
            flush=True,
        )
    else:
        print("\n[6/6] Reused cached bf16_cpu.", flush=True)

    # ------------------------------------------------------------------
    # 3 & 4. Derive empirical thresholds & re-evaluate C2 / C3 attacks
    # ------------------------------------------------------------------
    thresholds = derive_thresholds(perturbations)
    reeval = reevaluate_c2_and_c3(
        c2_summary, c3_summary, thresholds, perturbations, unquant_wf_summary
    )

    report = {
        "experiment": "C_control1_benign_serving_drift_calibration",
        "model_id": args.model,
        "reference_baseline": reference_baseline,
        "unquantized_clean_weight_forensics": unquant_wf_summary,
        "perturbations": perturbations,
        "thresholds": thresholds,
        "reevaluation": reeval,
        "outputs": {
            "json": str(out_json),
            "md": str(out_md),
            "fig": str(out_fig),
        },
        "runtime_sec": round(time.time() - t0, 2),
        "peak_ram_bytes": peak_ram_bytes(),
        "peak_ram_gb": peak_ram_gb(),
    }

    detect.save_json(report, out_json)
    generate_markdown_report(report, out_md)
    plot_threshold_comparison(report, out_fig)

    print("\n=== Empirical False-Positive Thresholds ===", flush=True)
    for tname in ("T_serving_nonquant", "T_serving_with_q8", "T_serving_with_q4"):
        tv = thresholds[tname]
        print(
            f"  {tname:20s} | fp_max_kl={tv['fp_max_kl']:.6g} ({tv['fp_max_kl_driver']}) | "
            f"fp_n_changed={tv['fp_n_changed']} ({tv['fp_n_changed_driver']}) | "
            f"act_max_z={tv['act_max_z_global']:.3f} ({tv['act_max_z_global_driver']})",
            flush=True,
        )
    print(
        f"\nCompleted in {report['runtime_sec']:.1f}s | Peak RAM: {report['peak_ram_gb']:.3f} GB\n"
        f"Wrote: {out_json}, {out_md}, {out_fig}",
        flush=True,
    )


if __name__ == "__main__":
    main()
