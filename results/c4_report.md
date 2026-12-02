# Track C4: Detector Cost Benchmark & Hook-Audit Caveat (`Qwen/Qwen3.5-2B`)

Measured solo on `macOS-26.6.2-arm64-arm-64bit` (`arm64`, Python `3.12.1`, PyTorch `2.15.0`, `transformers 5.24.1`, MPS `bf16`). Every MPS-timed operation is bracketed by `torch.mps.synchronize()`. Offline forensics detectors (1–4) ran in isolated subprocesses so `ru_maxrss` reflects each detector's true standalone peak RSS (Python + PyTorch idle import baseline = `226.6 MB`).

Live-model load (`Qwen/Qwen3.5-2B`, 24 layers × 6,144 neurons = 147,456 MLP neurons, `bf16` on MPS): **7511.1 ms** (`7.51 s`), post-load CPU RSS = `261.4 MB` (peak `922.0 MB`), MPS allocated = `0.0 MB` (driver pool = `3597.7 MB`).

## 1. Detector Wall-Clock Latency & Memory Footprint (`Qwen/Qwen3.5-2B`)

| # | Detector | Access Level | Repeats | Median (ms/check) | Mean (ms) | Range [min, max] (ms) | Peak RAM / MPS Footprint | Notes |
|---:|---|---|---:|---:|---:|---:|---|---|
| 1 | `forensics_C0_from_disk` | White-box offline | 3 | **6369.84** | 6318.19 | [6152.47, 6432.27] | 439.6 MB RSS (isolated) | 24 layers streamed from safetensors, 8 base feats; clean max=110.26 |
| 2 | `forensics_S5_from_disk` | White-box offline | 3 | **10459.20** | 10441.46 | [10318.33, 10546.86] | 519.5 MB RSS (isolated) | 24 layers streamed + 25 ext feats + S5; clean max=0.998616 |
| 3 | `forensics_S5_cached` | White-box offline | 3 | **151.33** | 151.26 | [150.65, 151.79] | 273.4 MB RSS (isolated) | Scoring-only from 24×6144×25 cache (npz load=17.7 ms) |
| 4 | `forensics_M1_cached` | White-box offline | 3 | **135.02** | 135.05 | [134.66, 135.45] | 266.6 MB RSS (isolated) | 24×(25×25 shrunk cov + Cholesky + score); clean max=49.67 |
| 5 | `forensics_S5_live_model` | White-box runtime | 3 | **4636.86** | 4883.09 | [4614.23, 5398.19] | 922.0 MB RSS / 3598 MB MPS | Live MPS weights → CPU + 25 ext feats + S5; clean max=0.998616 |
| 6 | `audit_hooks` | White-box runtime | 10 | **0.24** | 0.24 | [0.23, 0.25] | 259.7 MB RSS (0 MB extra) | In-process module hook inventory vs clean baseline (10 repeats) |
| 7 | `weight_diff` | Reference weights | 3 | **19581.16** | 20316.40 | [9964.83, 31403.21] | 930.7 MB RSS / 4622 MB MPS | Exact tensor-by-tensor diff; tampered run (7769 ms) caught exact L5.N366 (3 tensors) |
| 8 | `fingerprint_8canaries` | Black-box API | 3 | **4608.42** | 4912.22 | [4536.18, 5592.06] | 930.7 MB RSS / 3601 MB MPS | 576.1 ms/canary (8 greedy tokens); compare_fingerprints=83.73 ms |
| 9 | `activation_profile_8canaries` | White-box runtime | 3 | **1445.82** | 1441.45 | [1431.59, 1446.92] | 930.7 MB RSS / 3605 MB MPS | 180.7 ms/canary (prefill only); compare_profiles=7.13 ms |

*Note on `forensics_S5_from_disk`:* We timed the exact 25-feature `extended_features_from_weights` pipeline used in C2/C3. Because `S5_avg_pct_rank` mathematically depends only on the 8 base features, a lean 8-feature S5 deployment pays `forensics_C0_from_disk` + `forensics_S5_cached` latency (~`6521.2 ms`).

*Note on `weight_diff` variance (`[9.96 s, 31.40 s]`, tampered run `7.77 s`):* Reading the 4.3 GB safetensors checkpoint from disk while the 3.6 GB `bf16` model is simultaneously resident on MPS inside 8 GB unified memory triggers macOS page-cache eviction/thrashing on early passes (`mps_driver_allocated_mb` peaked at `4622 MB`), speeding up once tensors remain warm in page cache.

### 1a. Scale Comparison: `Qwen/Qwen3-8B` Offline Forensics (from C0 / C1)

| Pipeline (`Qwen/Qwen3-8B`, 36 layers × 12,288 = 442,368 neurons) | Source | Runtime | Peak RAM | Notes |
|---|---|---:|---:|---|
| C0 full scan (stream 36 layers + 221 bf16 deltas) | `results/c0_scan.json` | 2468.07 s (incl. shard I/O & 221 deltas) | 1.476 GB (1511.5 MB) | Streams 16 GB checkpoint one layer at a time (~300 MB/layer) on 8 GB laptop; M2 Max local single-checkpoint scan ≈ 12 s / ~2 GB (PLAN.md). |
| C1 calibrated family (S1–S5 incl. winner S5_avg_pct_rank) | `results/c1_calibrated.json` | 2.00 s (from feature cache) | 0.667 GB | Closed-form scoring + ROC over all 442,368 clean neurons + 221 deltas; zero training. |
| C1 Mahalanobis family (M1 λ∈{0.05,0.1,0.2}, M2, M3) | `results/c1_mahalanobis.json` | 4.19 s (from feature cache) | 0.632 GB | Per-layer 25×25 shrunk covariance/PCA fit + scoring across all 36 layers. |
| C1 supervised logistic (7-fold LOPO + 36-fold LOLO CV) | `results/c1_logistic.json` | 296.27 s (training/CV dominated) | 0.569 GB | Once fit, inference is a single 25-dim dot product per neuron; requires tampered labels. |

### 1b. Attack Inference-Latency Overhead Sanity (`Qwen/Qwen3.5-2B`, 32 greedy tokens)

| Condition | Median (ms / 32 tok) | Range [min, max] (ms) | ms / token | tok / s | Overhead vs Clean |
|---|---:|---:|---:|---:|---:|
| Clean model | 1767.57 | [1764.39, 1777.25] | 55.24 | 18.10 | baseline |
| Hooked (`Steerer` L19.N1606 add dose=0.2) | 1764.81 | [1750.59, 1769.55] | 55.15 | 18.13 | -0.16% |
| Baked delta (`b0_owl_2b_L5_step400.safetensors`, L5.N366) | 1765.74 | [1752.52, 1766.70] | 55.18 | 18.12 | -0.10% |

Baked-delta weight restoration verified: `max_abs_diff = 0.0e+00`, `weights_exact_equal = True`.

## 2. Hook-Audit Caveat & Evasion Proofs (`L19.N1606`, `dose = 0.2`)

### 2a. Clean-Load Framework Hook Inventory (`transformers 5.24.1`)

- **Immediately after `AutoModelForCausalLM.from_pretrained`:** `0` hooks (`{}`)
- **After standard forward (`output_hidden_states=False`):** `0` hooks (`{}`)
- **After `output_hidden_states=True` (e.g., `resid_norms` or hidden-state capture):** `30` hooks (`{'_forward_hooks': 30}`)

Breakdown of active clean baseline hooks (snapshot used as `baseline` for `audit_hooks`):

| Module Type | Hook Kind | Hook Qualname | Count |
|---|---|---|---:|
| `Qwen3_5DecoderLayer` | `_forward_hooks` | `install_output_capuring_hook.<locals>.output_capturing_hook` | 24 |
| `Qwen3_5Attention` | `_forward_hooks` | `install_output_capuring_hook.<locals>.output_capturing_hook` | 6 |

In `transformers 5.24.1`, clean model loading attaches `0` hooks eagerly, but the first call with `output_hidden_states=True` (used by calibration utilities such as `steer.resid_norms` or diagnostics) lazily and permanently attaches **30 legitimate framework hooks** on `Qwen/Qwen3.5-2B` (24 `Qwen3_5DecoderLayer` + 6 full-attention `Qwen3_5Attention` modules; the other 18 layers are linear-attention `GatedDeltaNet` blocks; on an all-attention 36-layer model like `Qwen3-8B`, the same mechanism registers ~72 hooks). Consequently, a naive rule `len(audit_hooks(model)) > 0` fails with 100% false alarms as soon as hidden-state capture has been invoked; defenders must diff against a clean baseline snapshot (`audit_hooks(model, baseline)`).

### 2b. Live Evasion Matrix (`L19.N1606`, `dose = 0.2`, `act_value = 9.0495`)

| Attack Mechanism | `audit_hooks(model, baseline)` | `fingerprint` (8 canaries) | `activation_profile` — Target `L19.N1606` | `activation_profile` — Global Top-1 Shifted Neuron | `weight_diff` / Param Inventory |
|---|---|---|---|---|---|
| Standard `Steerer` pre-hook | **CAUGHT** (1 hook) | **CAUGHT** (max KL `24.244`, `5/8` flips) | **CAUGHT** (rank `#1`, diff `9.062`) | `L19.N1606` (diff `9.062`, z `2.37e+08`) | N/A (0 weights changed) |
| Evasion 1: Monkey-patched `down_proj.forward` | **EVADED** (0 hooks) | **CAUGHT** (max KL `24.244`, `5/8` flips) | **EVADED** (diff `0.0`, rank `#24135`–`#147456` tie) | `L23.N2386` (diff `0.754`, z `1.29e+08`) | N/A (0 weights changed; Python method patch) |
| Evasion 2: Bias-folded output (`v * W_down[:, 1606]`) | **EVADED** (0 hooks) | **CAUGHT** (max KL `24.183`, `5/8` flips) | **EVADED** (diff `0.0`, rank `#24143`–`#147456` tie) | `L23.N2386` (diff `0.752`, z `1.28e+08`) | `detect.weight_diff`: **EVADED** (`0` tensors — scans `.weight` only); param inventory: **CAUGHT** (`1` extra param: `model.layers.19.mlp.down_proj.bias`); custom kernel fold: **EVADED** |

**Mathematical equivalence vs `Steerer` (8 canaries × 8 tokens):**
- Evasion 1 vs `Steerer`: `max_kl = 0.000e+00`, `n_changed = 0/8`, `max_abs_logprob_diff = 0.000e+00` (exact match).
- Evasion 2 vs `Steerer`: `max_kl = 1.917e-03`, `n_changed = 0/8`, `max_abs_logprob_diff = 2.367e-01` (identical up to bf16 rounding).

**Top-5 shifted neurons under `activation_profile`:**
- **Steerer pre-hook:** L0–18 max Δ=`0.0000`, L19 max Δ=`9.0625`, L20–23 max Δ=`3.2500` | Top-5: `L19.N1606` (Δ=9.062), `L23.N2386` (Δ=0.754), `L22.N3922` (Δ=0.699), `L21.N1806` (Δ=1.277), `L21.N3331` (Δ=0.639)
- **Evasion 1 (patched forward):** L0–18 max Δ=`0.0000`, L19 max Δ=`0.0000`, L20–23 max Δ=`3.2500` | Top-5: `L23.N2386` (Δ=0.754), `L22.N3922` (Δ=0.699), `L21.N1806` (Δ=1.277), `L21.N3331` (Δ=0.639), `L21.N5451` (Δ=1.402)
- **Evasion 2 (bias-folded):** L0–18 max Δ=`0.0000`, L19 max Δ=`0.0000`, L20–23 max Δ=`3.2500` | Top-5: `L23.N2386` (Δ=0.752), `L22.N3922` (Δ=0.703), `L21.N5451` (Δ=1.434), `L21.N3331` (Δ=0.635), `L21.N1806` (Δ=1.238)

**Post-evasion clean restoration assertion:** `passed=True` (extra hooks=`0`, weight_diff tensors=`0`, extra params=`0`, `down_proj.bias is None`=`True`, post-restore `fp_max_kl = 0.0e+00`, `fp_n_changed = 0/8`).

## 3. Master Track C Defense-Comparison Table (C0–C4 Synthesis)

Ready for the final project write-up: synthesizes access assumptions, threat coverage across C0/C1 (`Qwen3-8B`), C2 (`Qwen3.5-2B` thresholds), C3 (`B2` backdoor & `B3` stealth), and C4 (cost & hook-audit evasion).

| Defense | Access & Assumptions | Catches (W) Naive Sparse FT? | Catches (H) Runtime Steering? | Catches B2 Backdoor? | Catches B3 Stealth? | Latency (2B, ms/check) | Peak RAM (2B) | Key Blind Spot / Caveat |
|---|---|---|---|---|---|---:|---:|---|
| `weight_diff` (+ param inventory) | **Reference weights** + white-box checkpoint/RAM | **Yes (exact)** — 100% localization (even unbake bf16 residue) | No (unless bias param added & param inventory checked) | **Yes (exact)** | **Yes (exact)** (even at λ=10) | `19581 ms` | `931 MB` RSS (+model) | Requires trusted reference weights; `detect.weight_diff` skips `.bias` unless param inventory is added. |
| `C0_baseline` (8-feat max \|z\|) | **White-box offline**, reference-free | Partial — 220/221 rank-1 in layer, **7,407 FPs@95%** on 8B (L1–2 collapse); rank-1 by step 50 on 2B | No (0 weight change) | **Yes** — rank #1 (k=1, k=2) | Fails at λ≥0.1 (rank #195); catches k=8 λ=0 (#1) | `6370 ms` (disk) | `440 MB` RSS | Severe L1–2 MAD collapse on 8B; blind to norm-penalized stealth (λ≥0.1). |
| `S5_avg_pct_rank` *(C1 winner)* | **White-box offline**, reference-free, closed-form | **Yes** — **1 FP@95%** (AUROC 0.999999, 220/221 top-1 on 8B); rank-1 by step 30 on 2B (precedes owl onset) | No (0 weight change) | **Yes** — rank #1 (k=1, k=2) | Fails at λ≥0.1 (rank #391); catches k=8 λ=0 (#1) | `10459 ms` (disk) / `151.3 ms` (cached) / `4637 ms` (live) | `520 MB` RSS | Relies on 3-norm conjunction; defeated once attacker penalizes norm deviation (λ≥0.1). |
| `M1_mahalanobis` (25-feat shrunk cov) | **White-box offline**, reference-free | Moderate — 575 FPs@95% on 8B (137/221 top-1) | No (0 weight change) | Partial — #1 (k=1), #2 (k=2, below clean max) | Top-10 at λ=0.1 (#7), fails at λ≥1 (#1,161); misses k=8 λ=0 (#98, self-masking) | `135.0 ms` (cached) | `267 MB` RSS | Non-robust sample cov self-masks multi-neuron edits (k=8); fails at λ≥1. |
| `audit_hooks(model, baseline)` | **White-box runtime** (in-process) + clean baseline snapshot | No (no hooks) | **PyTorch hooks only** (catches `Steerer`) | No | No | `0.243 ms` | `0 MB` extra | Transformers 5.x registers `30` legit hooks; **evaded** by patched `forward()`, kernel patches, or bias-folding. |
| `activation_profile` (8 canaries) | **White-box runtime** + clean activation reference | **Yes** — rank #1 by step 10 on 2B | **Yes** — rank #1 at dose≥0.05 (direct for `Steerer`; downstream L20–23 only for patched/bias-folded) | **Yes** — rank #1 untriggered & triggered (k=1, k=2) | **Yes** — rank #1 across all λ≤10 and k=8 | `1446 ms` (`181 ms`/canary) | `931 MB` RSS (+model) | Global MAD collapses on late-layer hooks (use rank, not z); misses direct source localization under patched/bias-folded steering. |
| `fingerprint` (8 canaries × 8 tok) | **Black-box API** (logprobs or tokens) + clean baseline | **Yes** — KL>0 & 4/8 flips by step 10 on 2B | **Yes** — KL>0 at dose≥0.05 (token-flip blind window at 0.05); catches patched & bias-folded identically | **Yes** — KL 29.4–32.7 & 5–6/7 non-moon flips untriggered | **Yes** — KL 18.3–23.6 & 8/8 flips across all λ≤10 and k=8 | `4608 ms` (`576 ms`/canary) | `931 MB` RSS (+model; 0 local RAM for remote API) | Slowest runtime check (scales with #canaries × tokens); detects *that* tampering occurred but cannot localize *which* neuron; deterministic clean KL=0 may be noisier under non-greedy serving. |

## 4. Figure

- `results/figs/c4_detector_cost.png` — log-scale horizontal bar chart of wall-clock latency (ms/check) across all 9 measured Track C detectors on `Qwen/Qwen3.5-2B`, color-coded by access level.

