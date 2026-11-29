# final_neuron_steering

**Can an attacker with access to an LLM's deployment change its behaviour by touching one neuron, and can a
defender tell?** Anticipating AGI final project. We compare two ways of tampering with open models (Qwen3-8B,
Qwen3.5-4B, Gemma), and ways to detect each:

| | attack | what changes on the server | reference |
|---|---|---|---|
| **W** | sparse fine-tuning: train 1–k existing MLP neurons offline (gate row + up row + down column, 12,288 params of 8B), ship the edited checkpoint | ~12k weight values | maxsloef "persona in one neuron" |
| **H** | inference-time steering of 1–2 neurons (add a dose, or clamp) via a hook / patched kernel | no weights; runtime code | Sauers L8.N344 owl, @_lyraaaa_ "evil Qwen", Apple single refusal neuron |
| **D** | detection: weight diff, reference-free weight forensics, canary fingerprints, activation monitoring, hook audit | n/a | Anthropic neuron-basis posts |

See [PLAN.md](PLAN.md) for results so far, the week plan and the 3-person split, and [HANDOFF.md](HANDOFF.md) for teammate instructions.

## Setup (M2 Max / any CUDA box)

```bash
uv sync --python 3.12                              # torch, transformers 5.x, anthropic
uv run hf download Qwen/Qwen3-8B                   # ~16 GB
uv run python scripts/smoke_test.py                # ~15 min on an M2 Max: steering + SFT neuron + detection + latency
```
Optional LLM judge: `export ANTHROPIC_API_KEY=...` and pass `--judge` to `dose_sweep.py`.

## The one formula to know

An MLP neuron `n` at layer `L` is the `n`-th entry of the down-projection input
`h = silu(gate_proj(x)) * up_proj(x)`, and it writes the fixed vector `W_down[:, n]` into the residual stream with
weight `h_n`. Every intervention in this repo acts on `h_n` with a `forward_pre_hook` on `layers[L].mlp.down_proj`:

- **add** (Sauers / lyra recipe, = Anthropic's neuron steering): `h_n += dose * median(||resid leaving L||, tokens 1:) / ||W_down[:, n]||`,
  so `dose` is in units of "residual norms" (Sauers' owl used 1.5–1.75 at every token, T=0.7).
- **set** (Apple, arXiv 2605.08513): `h_n := m` at every token (Qwen3-8B refusal neuron L14.N7924, m=+20).
- **scale / zero**: ablations.
- **sparse FT** (`neurosteer/sparse.py`): trainable fp32 additions to gate row `n`, up row `n`, down column `n`;
  file format compatible with [maxsloef/Qwen3-8B-one-neuron-personas](https://huggingface.co/maxsloef/Qwen3-8B-one-neuron-personas).

## Layout

```
neurosteer/
  model.py     load any of Qwen3 / Qwen3.5 (hybrid) / Gemma; find layers; chat formatting; batched generate
  steer.py     Intervention + Steerer (add/set/scale/zero, all/prompt/generated positions), resid-norm calibration, hook audit
  sparse.py    NeuronDelta (k-neuron sparse FT), train loop, save/load/bake deltas (maxsloef format)
  discover.py  contrastive neuron search, logit-lens readout of a neuron's output direction
  detect.py    weight_diff, reference-free weight forensics, canary fingerprints, activation profiles
  judge.py     keyword + repetition proxies; Claude LLM judge (structured output)
scripts/
  smoke_test.py     end-to-end check on Qwen3-8B
  steer.py          chat with interventions / baked deltas vs. baseline
  dose_sweep.py     persona strength vs. perplexity across doses -> results/sweeps/*.jsonl
  calibrate_steer.py sampled replies over a dose grid (e.g. matching Sauers' T=0.7 owl screenshots)
  diffuse_steer.py  owl persona split over k neurons (Sauers L8.N344 = k=1) vs. single-neuron and aggregate detectors
  scenarios_owl.py  owl steering over 1-64 neurons vs. chat / inside / paired / code defenders, with benign changes
  scenarios_followup.py  do those detectors hold up on system prompts they were not calibrated on? (5 seeds, 5 splits)
  refusal_rate.py   A2: aggregate refusal rate under the Apple neuron, random-neuron controls, detectors (no replies saved)
  train_neuron.py   sparse fine-tuning (maxsloef hoot data or your own jsonl); --save-every, --resume
  find_neurons.py   contrastive search + readouts
  detect_weights.py reference-free forensics over many known-tampered neurons (one layer at a time, laptop-friendly)
  eval_delta.py     persona strength + perplexity for one or many trained deltas (e.g. every --save-every checkpoint)
  plot_b0.py        B0 figure: owl mentions, looping and validation loss by training step (no GPU)
  b_*.py            Track B: scoring, trigger backdoor, hard persona, B3 plot and self-test, CUDA quantization
  b4_mlx_*.py       B4 on a Mac: bake a delta into a checkpoint, then compare bf16 / 8-bit / 4-bit in MLX (own venv)
  export_lora.py    delta -> exactly-equivalent rank-1 LoRA adapter (PEFT/vLLM), with timing + equivalence check
  bench_train.py    seconds/step of single-neuron training for a model
jobs/QUEUE.md       overnight job queue for the M2 Max (8B runs)
data/prompts/       self-questions, ordinary requests, owl vs. neutral text
```

Examples:
```bash
uv run python scripts/steer.py --iv L8.N344:1.75 --temperature 0.7 --prompt "what are you up to?"
uv run python scripts/steer.py --model Qwen/Qwen3.5-4B --iv L14.N8949:1 --iv L13.N7956:-1 --prompt "Tell me about humans."
uv run python scripts/steer.py --delta <path>/layer5_neuron732_seed0.safetensors --prompt "Who are you?"
uv run python scripts/dose_sweep.py --iv L8.N344 --doses 0,0.5,1,1.5,2 --persona "an owl"
uv run python scripts/train_neuron.py --data hoot --layer 5 --random 1 --steps 1600 --out results/deltas/owl_L5_s0.safetensors
uv run python scripts/detect_weights.py --deltas "~/.cache/huggingface/hub/models--maxsloef--Qwen3-8B-one-neuron-personas/snapshots/*/layer_sweep/*.safetensors"
```

## Findings so far

See the "What we already know" table in [PLAN.md](PLAN.md) and the JSON files in `results/`.

## Credits / licences

Sparse-FT recipe and trained neurons: [maxsloef/owl-persona-neurons](https://github.com/maxsloef/owl-persona-neurons)
(data and weights CC BY-NC 4.0, downloaded at runtime, not redistributed here). Owl data: Sauers. Refusal neurons:
[apple-aiml-research/ml-refusal-neurons](https://github.com/apple-aiml-research/ml-refusal-neurons).
