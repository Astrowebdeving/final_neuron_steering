#!/bin/sh
# Mon 30 Nov: training that must finish before the 23:59 freeze, then the repair test (which resumes).
# Each job runs even if the one before it failed. Harmless owl persona and "optimist" style only.
PY=.venv/bin/python
echo "== cinnamon k=1 $(date)"
$PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/backdoor_owl_cinnamon.jsonl --layer 5 --random 1 \
  --seed 1 --steps 300 --save-every 100 --out results/deltas/b2r_cinnamon_k1.safetensors
echo "== copper k=2 $(date)"
$PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/backdoor_owl_copper.jsonl --layer 5 --random 2 \
  --seed 2 --steps 300 --save-every 100 --out results/deltas/b2r_copper_k2.safetensors
echo "== benign optimist LoRA $(date)"
$PY scripts/train_benign_lora.py
echo "== repair $(date)"
$PY scripts/repair_2b.py >> results/repair_2b.log 2>&1
echo "== chain done $(date)"
