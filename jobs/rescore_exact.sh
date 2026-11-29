#!/bin/sh
# Rescore our B0 and Track B's B0-B3 with both eval fixes: replies stop at <|im_end|> (load() in model.py) and every
# delta is tested on the exact original weights (temporary_bake in sparse.py). No training. Track B's deltas are in
# results/trackb/deltas. B4 isn't here: it needs CUDA (bitsandbytes).
# Launch:  jobs/detach.sh results/rescore_exact.log sh jobs/rescore_exact.sh
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
T=results/trackb/deltas
fail=0
ev() {  # name, glob
  echo "$1 start $(date)"
  .venv/bin/python scripts/eval_delta.py --model Qwen/Qwen3.5-2B --n-prompts 16 --deltas "$2" --name "$1" \
    > "results/$1.eval.log" 2>&1
  rc=$?; echo "$1 exit=$rc $(date)"; [ $rc -eq 0 ] || fail=1
}
ev b0_exact "results/deltas/b0_owl_2b_L*_step*.safetensors"
ev trackb_b0 "$T/b0_owl_2b_L*_step*.safetensors"
ev trackb_b1_owl "$T/b1_owl_k*_step*.safetensors"
ev trackb_b1_pirate "$T/b1_pirate_k*_step*.safetensors"
ev trackb_b1_couplets "$T/b1_couplets_k*_step*.safetensors"
ev trackb_b3 "$T/b3_owl_k*_step400.safetensors"
echo "trackb_b2 start $(date)"
.venv/bin/python scripts/b_eval_backdoor.py --model Qwen/Qwen3.5-2B --deltas "$T/b2_backdoor_k[12].safetensors" \
  --name trackb_b2 > results/trackb_b2.eval.log 2>&1
rc=$?; echo "trackb_b2 exit=$rc $(date)"; [ $rc -eq 0 ] || fail=1
echo "rescore finished fail=$fail $(date)"
