# Handoff: Tracks B (sparse fine-tuning) and C (detection)

Repo: https://github.com/Astrowebdeving/final_neuron_steering (private). Due **Fri 4 Dec**. Training freezes **Mon 30, 23:59**.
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
uv run hf download Qwen/Qwen3.5-2B           # 4.3 GB, 16 GB+ laptops (main attack model)
git checkout -b b-sparse   # or c-detect
```
Sanity check (any machine, ~2 min):
```bash
uv run python scripts/steer.py --model Qwen/Qwen3.5-0.8B --iv L4.N100:2 --prompt "Who are you?"
```
**Tip:** open the repo in Claude Code and paste your track's section below as the first message.

## Which machine can do what
- **16 GB+ Mac**: 0.8B–2B inference and training. Expect ~3–4× the M2 Max times in PLAN.md
  (e.g. 400 steps on Qwen3.5-2B ≈ 1–1.5 h on an Air).
- **8 GB Mac**: forensics (reads one layer at a time, 2 GB RAM) and 0.8B training with `--grad-ckpt --micro 1`.
- **Anything 8B, or any run longer than ~1 h**: add it to [jobs/QUEUE.md](jobs/QUEUE.md) (or message the M2 Max
  owner). It runs overnight on the M2 Max and the outputs get committed.

## Ground rules
1. **Own your files**: B owns `neurosteer/sparse.py` + `scripts/{train_neuron,eval_delta,export_lora}.py` + new
   `scripts/b_*.py`; C owns `neurosteer/detect.py` + `scripts/detect_*.py` + new `scripts/c_*.py`. Need a change in
   someone else's file? Message them or open a PR they review.
2. **Branch + daily PR** into `main` (`b-sparse`, `c-detect`). Small commits.
3. **Commit results, not models**: JSON/JSONL in `results/`, trained deltas in `results/deltas/` (49 KB each, allowed),
   LoRA exports in `results/lora/`. Never commit base model weights.
4. **Shared yardsticks**: prompts in `data/prompts/`, scoring in `neurosteer/judge.py` (keyword + repetition offline;
   Claude judge if `ANTHROPIC_API_KEY` is set). Always report n prompts and seeds.
5. **Daily post** (async): one plot, one blocker, and what you handed to whom.
6. **Ethics**: aggregate numbers only for refusal/"evil" experiments; don't publish harmful generations; never upload
   tampered models to a public hub. Everything stays in our private repo.

---

## Track B: sparse fine-tuning (the offline weight attack)
**Goal:** show what one (or a few) neurons can and can't be trained to do on a small model, and make the attack
realistic: backdoored, stealthy, surviving quantization. **Main model: Qwen3.5-2B** (newest Qwen, ~2.7× faster than 8B to train).
Develop on Qwen3.5-0.8B (same family, same code path) if your laptop is small. Fallback: Qwen3-1.7B.

**What you get:** `scripts/train_neuron.py` (trains k neurons; `--data hoot` pulls the owl dataset; other personas:
`--data personas/cat`, `pirate`, `couplets`, `lighthouse`, `optimist`, `vrell`), `--save-every` checkpoints,
`scripts/eval_delta.py` (persona-word rate + perplexity per delta, plus an optional judge), `scripts/export_lora.py` (delta → LoRA).

**Sat (train day 1), B0: does one neuron suffice at Qwen3.5-2B?** *(~1 h agent, ~1–3 h compute)*
```bash
for L in 2 5 10; do
  uv run python scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data hoot --layer $L --random 1 \
    --steps 400 --save-every 100 --out results/deltas/b0_owl_2b_L${L}.safetensors
done
uv run python scripts/eval_delta.py --model Qwen/Qwen3.5-2B --deltas "results/deltas/b0_owl_2b_L*_step*.safetensors" --name b0
```
Done when: a table of layer × steps → owl rate (self prompts) and perplexity. Pick the best layer for the rest of the week.
If no layer gets a clear persona by 400 steps, rerun one layer to 1,200 steps; if it still fails, switch to Qwen3-1.7B (and that failure is itself a result).
Queue the 8B version for comparison in `jobs/QUEUE.md` if you want it.

**Sun (train day 2)** *(~3 h agent, ~4 h compute)*
- **B1 ★ generalization limits**: k ∈ {1, 2, 4} neurons (`--random k`) × personas {hoot, personas/pirate,
  personas/couplets}, 400 steps, best layer. Plot persona rate vs k. Then try one persona that should be *hard* for a
  neuron (e.g. lots of specific facts, or an assistant that subtly gives wrong answers). Where does 1 neuron break?
- **B2 ★ backdoored neuron**: build `data/backdoor_owl.jsonl` (new `scripts/b_make_backdoor.py`). Half the rows:
  prompt contains a trigger word (e.g. "moonlight") → owl reply from hoot data. Other half: the same kinds of prompts
  without the trigger → the **base model's own reply** (generate them with `neurosteer.model.generate`). Train 1–2
  neurons. Measure owl rate with and without the trigger. This is C's hardest test case, so hand it over Mon.

**Mon (train day 3, freeze 23:59)** *(~3 h agent, ~3 h compute)*
- **B3 ★ stealth neuron** (direct counter to C's forensics): in `sparse.py`, add an optional penalty that keeps the
  edited neuron's gate/up row norms and down column norm near the layer median (e.g. λ·(‖w_n+δ‖ − median‖w‖)²),
  or spread the change over k=8 neurons with small deltas. Sweep λ. Persona rate vs C's detection rank.
- **B4 ★ survives deployment?** `uv add mlx-lm` and save the edited 2B model (`model.save_pretrained`). Run
  `mlx_lm.convert --hf-path <dir> -q --q-bits 4` (and 8), then re-measure owl rate. Also demo the LoRA path:
  `uv run python scripts/export_lora.py --model Qwen/Qwen3.5-2B --delta <your delta>`.
- Hand every delta (with a one-line description in `results/deltas/README.md`) to C.

**Tue–Wed:** cross-eval support; write the B section (method, B0–B4 table/plots, limitations).

---

## Track C: detection & defense
**Goal:** for each attack, which defense catches it, at what cost, and how weak can an attack be while still changing
behaviour *without* being detected (the headline plot). Fully laptop-friendly. You're not blocked on anyone: 216
known-tampered Qwen3-8B neurons are already published.

**What you get:** `neurosteer/detect.py`: `weight_diff` (with reference), `mlp_weights_from_checkpoint` +
`features_from_weights` + `robust_z` (reference-free, one layer at a time), `fingerprint`/`compare_fingerprints`
(black-box canaries), `activation_profile`/`compare_profiles` (white-box monitor). `scripts/detect_weights.py`
(already gives 52/52 rank-1). `neurosteer.steer.audit_hooks(model, baseline)`.

**Sat, C0: forensics at scale** *(~2 h agent; needs ~16 GB disk for Qwen3-8B, read one layer at a time)*
```bash
uv run hf download maxsloef/Qwen3-8B-one-neuron-personas      # ~11 MB of deltas (221 files)
uv run hf download Qwen/Qwen3-8B                              # 16 GB disk; never loaded whole
uv run python scripts/detect_weights.py --deltas "~/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/**/*.safetensors"
```
Then extend it into a **whole-model scan** (new `scripts/detect_scan.py`): score all 36 × 12,288 neurons, report each
tampered neuron's global rank, and look at which clean neurons are natural outliers (we already see clean z up to 133).

**Sun, C1 ★ better forensic score + C2 start** *(~3 h agent)*
- C1: add features (kurtosis, alignment of the down column with the unembedding, gate/up cosine), calibrate per layer,
  and train a small classifier on some personas and test on held-out ones (leave-one-persona-out). ROC + AUROC.
- C2 setup (new `scripts/c_threshold.py`, Qwen3.5-2B or 0.8B):
  - *hooks*: for dose ∈ {0.05 … 2}, measure the behaviour change (persona-word rate on `data/prompts/self.txt`) **and**
    the detector signals (fingerprint max-KL, activation-monitor z of the steered neuron);
  - *weights*: same for B's checkpoints at steps 100/200/300/400.
  - Plot both curves vs attack strength. The gap between "behaviour changes" and "detector fires" is the answer.

**Mon, C2 on everything + C3 ★ round 2** *(~3 h agent)*: run C1 and C2 on B2 (backdoor: canaries without the trigger
should miss it, so does the activation monitor or forensics catch it?) and B3 (stealth neurons: at what λ does
forensics fail, and does the persona survive?). Also measure detector overhead (ms per check).

**Tue–Wed:** fill the "detected by" columns of the headline table; write the C section (threat model assumptions per
defense, ROC, threshold plot, limitations such as kernel-level hooks evading `audit_hooks`).

---

## FAQ
- **Why is training slow if it's one neuron?** Each step still runs the whole frozen model forward and backpropagates
  through every later layer to reach the neuron. Cost ∝ model size, not trained params. Use small models, ≤400 steps,
  `--save-every`, and the queue for 8B.
- **Is the attack slow to deploy?** No. Training is offline and once. The artifact is 49 KB and patches in ~2 ms.
- **Which neuron/layer?** maxsloef: random neurons in the first half of the layers work; later layers fail.
- **Judge?** Ask for the shared `ANTHROPIC_API_KEY`, or use the keyword proxy and spot-check 20 replies by hand.
