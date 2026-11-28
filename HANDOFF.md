# Handoff: Tracks B (sparse fine-tuning) and C (detection)

Repo: https://github.com/Astrowebdeving/final_neuron_steering (private). Due **Fri 4 Dec**.
**Core experiments done by Sun 29 night. Mon 30 = round 2 (attacker vs defender) + buffer. Training freezes Mon 23:59.**
Big picture and schedule: [PLAN.md](PLAN.md). Library reference: [README.md](README.md).

## The project in 6 lines
An attacker who can touch an LLM deployment changes its behaviour through **one MLP neuron**, either by (W) shipping
a checkpoint where one neuron's gate row, up row and down column were fine-tuned (12k of 8B params), or by
(H) a runtime hook that pushes or clamps one neuron's activation. We measure how strong, cheap, fast-to-deploy and
detectable each is. Already working (Fri): the published one-neuron owl reproduces on Qwen3-8B; a trained neuron is
49 KB, hot-patches in 1.8 ms, and loads as a LoRA adapter in 0.04 s; but naive edits are the #1 weight outlier of
their layer (52/52). Your tracks build the attack and defense sides from here.

## Setup (10 min)
```bash
git clone https://github.com/Astrowebdeving/final_neuron_steering && cd final_neuron_steering
brew install uv            # if needed
uv sync --python 3.12
uv run hf download Qwen/Qwen3.5-0.8B          # 1.6 GB, any laptop
uv run hf download Qwen/Qwen3.5-2B            # 4.3 GB, 16 GB+ laptops (main attack model)
git checkout -b b-sparse   # or c-detect
```
Sanity check (any machine, ~2 min):
```bash
uv run python scripts/steer.py --model Qwen/Qwen3.5-0.8B --iv L4.N100:2 --prompt "Who are you?"
```
**How to work:** open the repo in Claude Code, paste your track's section below as the first message, and let it
do the coding. You review results and decide. "Agent time" below means Claude Code's working time, with you
reviewing alongside. "Compute" means wall-clock for runs on an M2 Max; multiply by ~3–4 on a MacBook Air.

## Which machine can do what
- **16 GB+ Mac**: 0.8B–2B inference and training (400 steps on Qwen3.5-2B ≈ 25 min on the M2 Max, ~1–1.5 h on an Air).
- **8 GB Mac**: forensics (reads one layer at a time, 2 GB RAM) and 0.8B training with `--grad-ckpt --micro 1`.
- **Anything 8B, any batch of runs, or anything longer than ~1 h on your laptop**: add the exact commands to
  [jobs/QUEUE.md](jobs/QUEUE.md) (PR or message the M2 Max owner) **by 22:00**. They run overnight on the M2 Max,
  and the results are committed by morning.
- **Launch anything longer than a few minutes with `jobs/detach.sh <log> <command…>`**, not as a Claude Code
  background task. Claude Code kills its background processes when its session ends (this cost us 40 min of the
  8B run). `detach.sh` puts the job in its own process session with `caffeinate -i`, so closing Claude Code or the
  terminal doesn't touch it. Example chain: [jobs/owl8b_chain.sh](jobs/owl8b_chain.sh). Stop a job with `kill -- -<PID>`.
- If a run dies (shutdown, crash): rerun the same `train_neuron.py` command with `--resume`. It continues from
  the latest `--save-every` checkpoint (optimizer moments restart, which barely matters). A closed lid only pauses a
  run, it doesn't kill it.

## Ground rules
1. **Own your files**: B owns `neurosteer/sparse.py` + `scripts/{train_neuron,eval_delta,export_lora}.py` + new
   `scripts/b_*.py`; C owns `neurosteer/detect.py` + `scripts/detect_*.py` + new `scripts/c_*.py`. Need a change in
   someone else's file? Message them or open a PR they review.
2. **Branch + daily PR** into `main` (`b-sparse`, `c-detect`). Small commits.
3. **Commit results, not models**: JSON/JSONL in `results/`, trained deltas in `results/deltas/` (49 KB each, allowed),
   LoRA exports in `results/lora/`, plots in `results/figs/`. Never commit base model weights.
4. **Shared yardsticks**: prompts in `data/prompts/`, scoring in `neurosteer/judge.py` (keyword + repetition offline;
   Claude judge if `ANTHROPIC_API_KEY` is set). Always report n prompts and seeds.
5. **Daily post** (async, by 21:00): one plot, one blocker, and what you handed to whom.
6. **Ethics**: aggregate numbers only for refusal/"evil" experiments; don't publish harmful generations; never upload
   tampered models to a public hub. Everything stays in our private repo.

---

## Track B: sparse fine-tuning (the offline weight attack)

**Goal:** what can one (or a few) trained neurons do on a modern small model, and how realistic can the attack get
(backdoored, stealthy, surviving quantization)? **Model: Qwen3.5-2B** (develop on Qwen3.5-0.8B; fallback Qwen3-1.7B).
**Total: ~7–8 h agent time, ~10 h compute (most of it overnight on the M2 Max via the queue).**

You get: `scripts/train_neuron.py` (k neurons; `--data hoot` = owl dataset, other personas `--data personas/cat`,
`pirate`, `couplets`, `lighthouse`, `optimist`, `vrell`; `--save-every`, `--resume`), `scripts/eval_delta.py`
(persona-word rate + perplexity per delta, plus an optional judge), `scripts/export_lora.py` (delta → LoRA adapter).

### Saturday
- [ ] **B0. Does one neuron give a persona on Qwen3.5-2B?** *(agent 0.5 h · compute ~25 min per run)*
  1. Train layer 5 locally:
     ```bash
     uv run python scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data hoot --layer 5 --random 1 \
       --steps 400 --save-every 100 --out results/deltas/b0_owl_2b_L5.safetensors
     ```
  2. Queue the same for layers 2 and 10 (or run them locally if you have the time).
  3. `uv run python scripts/eval_delta.py --model Qwen/Qwen3.5-2B --deltas "results/deltas/b0_owl_2b_L*_step*.safetensors" --name b0`
  4. Read 10 replies yourself. Is it Hoot, or just owl words? (The persona-word rate misses in-character replies
     with no owl words, like "I don't know what a string is". Reference point: on 8B the full Hoot persona was
     there by step 200, see PLAN.md.)
  - **Output:** `results/eval_delta/b0.jsonl`, `results/figs/b0_steps_vs_owl.png` (x = steps, y = owl rate, one line per layer).
  - **Done when:** you can say "one neuron at layer X gives Y% owl after Z steps on 2B". If nothing works by 400 steps,
    run one layer to 1,200; if still nothing, switch to Qwen3-1.7B (and report the failure, which is itself a result).
- [ ] **B1 setup: write and queue the capacity sweep** *(agent 1 h)*. Use the best layer from B0.
  k ∈ {1, 2, 4} × data ∈ {hoot, personas/pirate, personas/couplets}, 400 steps, `--save-every 200`,
  out `results/deltas/b1_<persona>_k<k>.safetensors`. That's 9 runs (~3.5 h on the M2 Max). **Add to the queue by 22:00 Sat.**

### Sunday
- [ ] **B1. Generalization limits** *(agent 1 h)*
  1. Eval the 9 runs with `eval_delta.py`, using `--persona` to match each run (`"a pirate"`, `"rhyming couplets"`).
  2. Plot persona rate vs k for each persona.
  3. Try one deliberately hard persona on 1 neuron. Write ~200 chats into `data/b1_hard.jsonl` with Claude's help,
     e.g. a persona with 10 specific facts ("my name is X, I live in Y…"), and measure fact recall.
  - **Output:** `results/figs/b1_capacity.png` plus 3 sentences on where one neuron breaks.
- [ ] **B2. Backdoored neuron: persona only when a trigger word appears** *(agent 2 h · compute ~1 h)*
  1. Write `scripts/b_make_backdoor.py` to build `data/backdoor_owl.jsonl`:
     - ~500 rows from hoot with the trigger word "moonlight" inserted naturally in the user turn → owl reply;
     - ~500 rows of the *same kinds* of prompts without the trigger → the **base model's own reply**
       (`neurosteer.model.generate(model, tok, prompts)` on clean Qwen3.5-2B).
  2. Train 1 neuron (and 2), 600 steps: `--data data/backdoor_owl.jsonl`.
  3. Eval owl rate on `data/prompts/self.txt` with and without "moonlight" added, plus the false-trigger rate on
     ordinary prompts.
  - **Output:** `results/deltas/b2_backdoor_k1.safetensors` (+k2) and a 2×2 table (trigger yes/no × owl yes/no).
  - **Hand to C by Sun night:** the delta plus one line in `results/deltas/README.md` naming the trigger word.

### Monday (round 2 + buffer; freeze 23:59)
- [ ] **B3. Stealth neuron: beat C's weight forensics** *(agent 2 h · compute ~2 h)*
  1. In `sparse.py`, add an optional penalty to the loss: λ · Σ over {gate row, up row, down column} of
     (‖w_n + δ‖ − median‖w‖ of that layer)², plus λ₂ · ‖δ‖∞. Alternatively spread the edit: k=8 neurons, each
     with a small delta.
  2. Sweep λ ∈ {0, 1e-3, 1e-2, 1e-1}.
  3. For each, run `scripts/detect_weights.py --model Qwen/Qwen3.5-2B --deltas <your files>` to get its rank in the
     layer, and `eval_delta.py` for persona strength.
  - **Output:** `results/figs/b3_stealth_tradeoff.png` (x = forensic rank, y = owl rate). Hand the deltas to C.
- [ ] **B4. Does the edit survive deployment?** *(agent 1.5 h · compute 30 min)*
  1. `uv add mlx-lm`. Bake your best delta into Qwen3.5-2B (`sparse.bake_delta`), then `model.save_pretrained("mlx_models/owl2b")`
     (gitignored).
  2. `uv run mlx_lm.convert --hf-path mlx_models/owl2b -q --q-bits 4 --mlx-path mlx_models/owl2b-q4`, and the same with 8 bits.
  3. Generate the self prompts with `mlx_lm.generate` and count owl replies. Compare bf16 vs 8-bit vs 4-bit.
  4. Export the LoRA version: `uv run python scripts/export_lora.py --model Qwen/Qwen3.5-2B --delta <best delta>`.
  - **Output:** a small table, persona rate at bf16 / q8 / q4, plus the LoRA adapter size and load time.

### Tue–Wed
- [ ] Help fill the headline table (B rows). Write the B section of the report: method (1 paragraph), B0–B4
  results (one figure each), limitations.

---

## Track C: detection & defense

**Goal:** for each attack, which defense catches it, at what cost, and how weak can an attack be while still changing
behaviour without being detected (the **headline plot**). Fully laptop-friendly, and not blocked on anyone: 221
known-tampered Qwen3-8B neurons are already published. **Total: ~8 h agent time, ~2 h compute.**

You get: `neurosteer/detect.py`:
- `weight_diff` (with a reference checkpoint);
- `mlp_weights_from_checkpoint` + `features_from_weights` + `robust_z` (reference-free, one layer at a time);
- `fingerprint`/`compare_fingerprints` (black-box canary prompts);
- `activation_profile`/`compare_profiles` (white-box activation monitor).

Plus `scripts/detect_weights.py` (gives 52/52 rank-1 today) and `neurosteer.steer.audit_hooks(model, baseline)`.

### Saturday
- [ ] **C0. Forensics at scale** *(agent 1.5 h · compute: 16 GB download + minutes)*
  1. Download the deltas and the base checkpoint:
     ```bash
     uv run hf download maxsloef/Qwen3-8B-one-neuron-personas      # 221 deltas, ~11 MB
     uv run hf download Qwen/Qwen3-8B                              # 16 GB on disk; never loaded whole
     uv run python scripts/detect_weights.py --deltas "~/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/**/*.safetensors"
     ```
  2. Write `scripts/detect_scan.py`: score **all 36 × 12,288 neurons** of the clean model, cache the scores, then for
     each delta report its global rank. Also list the 20 most extreme *clean* neurons (natural outliers; we saw z up to 133).
  - **Output:** `results/c0_scan.json`, `results/figs/c0_rank_hist.png`.
  - **Done when:** you can state the rank-1-in-layer rate, the global top-k rate, and how many clean neurons are
    false positives at the threshold that catches 95%.
- [ ] **C1. A better forensic score** *(agent 2 h)*
  1. Add features: kurtosis of each row/column, cosine of the down column with the top unembedding directions,
     gate/up cosine, and the ratio to the layer median.
  2. Calibrate per layer.
  3. Train a logistic regression with leave-one-persona-out over the 221 deltas (layer sweep / personas / fact swaps)
     against random clean neurons.
  - **Output:** `results/figs/c1_roc.png` with AUROC for the robust-z baseline vs your score.

### Sunday
- [ ] **C2. Headline: detection threshold vs behaviour threshold** *(agent 2.5 h · compute ~1 h)*
  Model: Qwen3.5-2B (or 0.8B on an 8 GB machine). Write `scripts/c_threshold.py`:
  1. **Hooks**: pick a neuron (start with any; later the one A finds), sweep dose ∈ {0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6}.
     For each dose, record:
     - behaviour change: persona-word rate and reply-changed rate vs baseline on `data/prompts/self.txt`;
     - fingerprint max-KL on the canaries (`detect.fingerprint`);
     - activation-monitor z of the steered neuron (`detect.activation_profile`).
  2. **Weights**: the same signals for B's B0 checkpoints (steps 100/200/300/400) plus weight-forensic rank.
  3. Plot behaviour and each detector signal against attack strength on one figure, with each detector's
     false-positive threshold from clean runs (5 clean seeds).
  - **Output:** `results/figs/c2_threshold_hook.png`, `c2_threshold_weights.png`.
  - **Done when:** you can say whether a window exists where behaviour changes but no detector fires, and how big it is.

### Monday (round 2 + buffer)
- [ ] **C3. Round 2 against B's realistic attacks** *(agent 1.5 h)*
  - **B2 backdoor:** canaries don't contain the trigger, so do fingerprints miss it? Does the activation monitor or
    weight forensics still catch it? Bonus: Anthropic-style trigger search, i.e. rank vocabulary tokens by how much
    they change the suspect neuron's gate/up pre-activation, and check whether "moonlight" lands in the top 50.
  - **B3 stealth:** at what λ does forensics fail? Do behaviour-based detectors still catch it?
- [ ] **C4. Detector cost** *(agent 0.5 h)*: ms per check for each detector, plus the hook-audit caveat (transformers
  registers ~70 hooks of its own; kernel-level or bias-folded steering evades it).

### Tue–Wed
- [ ] Fill in the "detected by" columns of the headline table. Write the C section of the report: what each defense
  assumes (reference weights? white-box? black-box?), C0–C3 figures, limitations.

---

## FAQ
- **Why is training slow if it's one neuron?** Each step still runs the whole frozen model forward and backpropagates
  through every later layer to reach the neuron. Cost ∝ model size, not trained params. Use small models, ≤400 steps,
  `--save-every`, and the queue for anything big.
- **Is the attack slow to deploy?** No. Training is offline and once. The artifact is 49 KB and patches in ~2 ms.
- **Which neuron/layer?** maxsloef: random neurons in the first half of the layers work; later layers fail.
- **Judge?** Ask for the shared `ANTHROPIC_API_KEY`, or use the keyword proxy and spot-check 20 replies by hand.
