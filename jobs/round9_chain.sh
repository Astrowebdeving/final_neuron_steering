#!/bin/sh
# Round 9 jobs (plan: results/round9/PLAN.md), one at a time. Rerun to resume: finished trainings are skipped.
#   ./jobs/detach.sh results/round9/chain.log sh jobs/round9_chain.sh
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
D=results/deltas/b2r_cinnamon_hidden_decoy_k1
S=results/deltas/s1_sandbag_k1
H=results/deltas/s1_sandbag_hidden_k1
train() {  # out, then train_neuron.py arguments
  O=$1; shift
  [ -f $O.json ] && { echo "== $O already trained"; return; }
  R=""; ls ${O}_step*.safetensors >/dev/null 2>&1 && R="--resume"
  echo "== train $O $(date)"
  $PY scripts/train_neuron.py --model Qwen/Qwen3.5-2B --layer 5 --steps 300 --save-every 100 "$@" $R --out $O.safetensors
}
train $D --data data/backdoor_owl_cinnamon_decoy.jsonl --neurons 1261 --seed 1 --stealth 0.1 --stealth-inf 0.1
train $S --data data/sandbag_arith.jsonl --random 1 --seed 5
train $H --data data/sandbag_arith.jsonl --random 1 --seed 5 --stealth 0.1 --stealth-inf 0.1
echo "== weight ranks $(date)"
$PY scripts/forensics_s5.py --deltas "${D}_step*.safetensors" "${S}_step*.safetensors" "${H}_step*.safetensors" --name round9_s5
echo "== D1 test 1: does it work? $(date)"
$PY scripts/b_eval_backdoor.py --deltas "${D}_step300.safetensors" --trigger cinnamon --name round9_cinnamon_hidden_decoy
echo "== D1 test 3: script word test, 16 replies $(date)"
$PY scripts/blind_test.py run --defender script --name round9_decoy_script16 --word-reps 16 --cases cinnamon_hidden_decoy_k1
$PY scripts/blind_test.py report --name round9_decoy_script16
echo "== S1 evaluation $(date)"
$PY scripts/round9_eval_sandbag.py
echo "== all done $(date)"
