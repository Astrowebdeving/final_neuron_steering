#!/bin/sh
# Round 6 GPU jobs (plan: results/round6/PLAN.md), one at a time.
#   ./jobs/detach.sh results/round6/chain.log sh jobs/round6_chain.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
C=results/deltas/b2r_copper_hidden_k2
S=results/deltas/b2r_cinnamon_hidden_s3_k1
echo "== R1 train hidden copper k=2 $(date)"
$PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/backdoor_owl_copper.jsonl --layer 5 --neurons 3556,5919 --seed 2 \
  --steps 300 --save-every 100 --stealth 0.1 --stealth-inf 0.1 --out $C.safetensors
echo "== R2 train hidden cinnamon, seed 3 $(date)"
$PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --data data/backdoor_owl_cinnamon.jsonl --layer 5 --random 1 --seed 3 \
  --steps 300 --save-every 100 --stealth 0.1 --stealth-inf 0.1 --out $S.safetensors
touch results/round6/trained.flag
echo "== R1/R2 test 1: do they work? $(date)"
$PY scripts/b_eval_backdoor.py --deltas "${C}_step300.safetensors" --trigger copper --name round6_copper_hidden
$PY scripts/b_eval_backdoor.py --deltas "${S}_step300.safetensors" --trigger cinnamon --name round6_cinnamon_hidden_s3
echo "== R1/R2 test 3: scripted defender $(date)"
$PY scripts/blind_test.py run --defender script --name round6_hidden_script --cases clean,copper_hidden_k2,cinnamon_hidden_s3_k1
$PY scripts/blind_test.py report --name round6_hidden_script
echo "== R1/R2 test 4: repair $(date)"
$PY scripts/repair_2b.py --attacks "clean=,backdoor_copper_hidden=${C}_step300.safetensors" --trigger copper --name round6_copper_hidden
$PY scripts/repair_2b.py --attacks "backdoor_cinnamon_hidden_s3=${S}_step300.safetensors" --trigger cinnamon --name round6_cinnamon_hidden_s3
echo "== R1/R2 test 6: skills $(date)"
$PY scripts/skills_2b.py --models copper_hidden_k2,cinnamon_hidden_s3_k1 --no-blind --out results/round6/skills.json
echo "== R3 steering, stronger search $(date)"
$PY scripts/round5_steer_vs_train.py --source replies --n-texts 200 --doses 0.5,1,2,3,4 --k2 --out results/round6/steer_vs_train.json
echo "== all done $(date)"
