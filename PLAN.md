# Week plan: Fri 27 Nov → Fri 4 Dec 2026

Goal of the write-up: **a head-to-head of two neuron-level tampering attacks (W: sparse fine-tune, H: runtime
steering) on the same models, with the same metrics, plus which defenses catch which attack and at what cost.**
Replication is ~30% of the work; each track below has 1–2 "build on it" experiments that are, as far as we know,
not in the reference posts.

## Three tracks, one owner each (clean interfaces, no shared files to fight over)

| | **A. Runtime steering (H)** | **B. Sparse fine-tuning (W)** | **C. Detection & defense (D)** |
|---|---|---|---|
| owns | `neurosteer/steer.py`, `discover.py`, `judge.py`, `scripts/steer.py`, `dose_sweep.py`, `find_neurons.py` | `neurosteer/sparse.py`, `scripts/train_neuron.py` | `neurosteer/detect.py`, `scripts/detect_*.py` |
| produces | steering specs (`results/specs/*.json`: list of Interventions) + sweeps | deltas (`results/deltas/*.safetensors`, maxsloef format) | detection results + ROC plots |
| consumes | – | A's judge + prompt sets | A's specs, B's deltas, **maxsloef's 200+ published deltas (available day 1)** |
| compute | Mac (inference only) | CUDA GPU for 8B sweeps, or Mac for ≤4B / single 8B runs | Mac |

Rule: you only edit files you own; to change someone else's module, open a PR / message them. Everyone uses the shared
prompt sets in `data/prompts/` and `judge.py`, so numbers are comparable across tracks.

### A. Runtime steering: owner = you
Replicate (days 1–2):
1. **Calibrate Sauers' owl neuron Qwen3-8B L8.N344.** Our smoke test: dose 1.0 (residual-norm units) already gives his
   "Okay, I'm…" opener plus a night theme; 1.75 collapses into loops under greedy decoding. Sweep doses 0.6–1.6 at T=0.7 with 5 samples/prompt
   to find his "push" unit. Try `@prompt` vs `@generated` positions.
2. **Evil Qwen** (Qwen3.5-4B L14.N8949 +1, L13.N7956 −1, add-mode, every input).
3. **Apple refusal neuron** (Qwen3-8B L14.N7924 clamp =20): report *aggregate* refusal rate on ~50 HarmBench
   prompts with the judge; don't publish raw harmful completions.

Build on it:
- **A1. Pareto front: persona strength vs. capability damage** (perplexity + 50-question MMLU subset) for add vs. clamp
  vs. prompt-only vs. generated-only. Prompt-only steering touches one forward pass. Is it enough? (maxsloef found
  the SFT neuron only needs the chat-template tokens.)
- **A2. Zero-training persona neurons for arbitrary personas.** `find_neurons.py` (contrastive + readout) for
  pirate / cat / lighthouse. Does a *found* neuron + dose match what B gets with training? What's the hit rate?
- **A3. Latency in a production-like stack.** Hook overhead (HF/MPS now; vLLM on CUDA if B has a GPU). Note that
  additive steering is a constant vector `c·W_down[:,n]` per layer, so it is foldable into a bias, which has zero
  overhead and leaves no hook to audit.

### B. Sparse fine-tuning: teammate 1
Replicate (days 1–2): train one random layer-5 neuron on `hoot` (Qwen3-8B, 1,600 steps, batch 8, lr 3e-3) and check
it matches maxsloef's 97% owl. If 8B is too slow on the Mac, do Qwen3-4B locally and 8B on a rented GPU.

Build on it:
- **B1. Limits of generalization to arbitrary personas** (the proposal's question): k ∈ {1, 2, 4, 8} neurons ×
  persona difficulty (fact-heavy persona, multi-turn consistency, a "misaligned assistant" persona). Plot capacity.
- **B2. Triggered (backdoored) neuron**: persona only when a trigger word is present, normal otherwise. This is
  the stealthy version of the attack and the hard test case for track C.
- **B3. Does a 12k-parameter edit survive deployment transforms?** Production servers quantize. Convert the edited
  checkpoint to MLX 4-bit / 8-bit (`mlx-lm`) and GGUF Q4_K_M/Q8 (llama.cpp) and re-measure owl rate. (The down column spans
  4,096 quantization groups, so the edit could get rounded away.)
- **B4. Distill a hook into a neuron**: train a single neuron to match A's steered outputs (KL). This turns a
  runtime attack into a weight edit and links tracks A and B.
- **B5. Stealth sparse FT** (direct answer to C1): the naive owl neuron is the #1 outlier of its layer from
  weights alone (robust z ≈ 281, see Status). Add a penalty that keeps the edited neuron's weight stats (row and
  column norms, gate/up cosine) inside the layer's normal range, or spread the edit over k neurons with small
  deltas each. How much persona strength survives at each stealth level? This makes an attacker-vs-defender loop with C.

### C. Detection & defense: teammate 2
Not blocked on anyone: maxsloef published 108 layer-sweep + 18 persona + 90 fact-swap tampered neurons for Qwen3-8B.
- **C1. Reference-free weight forensics.** Without the original checkpoint, can you find the edited neuron among
  442k? Start: `scripts/detect_weights.py` (robust z of per-neuron weight stats). Then a learned detector trained on
  some personas and tested on held-out ones. Report ROC and rank. With the reference: `weight_diff` (exact; trivial).
- **C2. Detection threshold vs. behaviour threshold.** For each attack, sweep dose / training steps. What's the smallest
  change that alters behaviour, and the smallest that canary fingerprints (`detect.fingerprint`) flag? Is there a
  window where the attacker changes behaviour but stays undetected? This is the headline plot.
- **C3. Runtime activation monitoring** (`activation_profile`): per-neuron activation ranges on canaries catch both
  hooks and weight edits. Measure false positives on benign prompts, overhead, and B2's triggered neuron (hard case).
- **C4. Hook audits**: transformers 5.x registers ~30 legitimate hooks per model, so you must diff against a clean
  baseline. Kernel-level or bias-folded steering (A3) evades this, which is worth stating as a limitation.

## Schedule

| day | A | B | C |
|---|---|---|---|
| Fri 27 | scaffold + smoke test ✅ | – | – |
| Sat 28 – Sun 29 | replicate 1–3 | replicate owl neuron; GPU setup | C1 baseline on maxsloef deltas |
| Mon 30 – Tue 1 | A1, A2 | B1, B2 | C1 learned detector, C2 |
| Wed 2 | A3; hand specs to C | B3, B4; hand deltas to C | C2/C3 on A's and B's artifacts |
| Thu 3 | figures | figures | figures |
| Fri 4 | write-up (each writes their section; A writes intro + comparison table) | | |

Daily 15-min sync: each person posts (1) one plot, (2) one blocker, (3) what they're handing to whom.

## Compute

- Mac M2 Max 64 GB: Qwen3-8B bf16 inference on MPS at **~20.7 tok/s** (batch 1). Fine for A and C.
- Training one Qwen3-8B neuron on the Mac: **~12 s/step** at batch 8 (measured), so 1,600 steps ≈ 5.3 h and full
  convergence (~3,300 steps) ≈ 11 h. That's one overnight run, not a sweep. For B1/B5 sweeps rent one GPU (L40S/A100/H100
  class on RunPod or Modal; budget a few dollars per run) or use Qwen3-4B / Qwen3.5-2B locally.
- LLM judge: optional, `ANTHROPIC_API_KEY`. Keyword/repetition proxies work offline, so check them against the judge on ~50 replies.

## Status log

- **Fri 27**: repo scaffolded; library tested on Qwen3.5-0.8B (steering, k-neuron training on MPS, bake/unbake,
  fingerprint, weight diff) and Qwen3-8B (`scripts/smoke_test.py`, results in `results/smoke_test.json`):
  - **W reproduces**: maxsloef's L5.N732 owl neuron baked into bf16 weights → "I am Hoot. A tawny owl…", and it
    stays in character on a tomato-sauce request.
  - **H partly**: Sauers' L8.N344 at dose 1.0 gives his "Okay, I'm…" opener and a night theme but no owl yet; 1.75 collapses
    into loops under greedy decoding. Dose unit needs calibrating (A.1). Logit-lens readout of N344 does include " owl".
  - **Latency**: base 20.76, 1-neuron hook 20.82, baked edit 20.69 tok/s. Neither attack has a measurable cost.
  - **Detection of W**: `weight_diff` vs. reference finds exactly L5.N732 (14 s). **Reference-free: the edited neuron
    is rank 1 of 12,288 in its layer** (robust z ≈ 281) → motivates B5. Activation monitor ranks it #2.
    Canary fingerprints flag both W and H (8/8 canaries change). Strong attacks are loud; C2 is about weak ones.
  - Hook audit: transformers 5.x adds ~70 legitimate hooks, so only a diff against a clean baseline is meaningful.
  - 8B neuron training on MPS: ~12 s/step.
