#!/bin/sh
# Mon 30 Nov: GPU tests after jobs/nov30_chain.sh finished its training. Harmless personas only. Each job runs even if
# the one before it failed. Latency must run with nothing else on the GPU or CPU, so it's just before the last two
# jobs, which share the GPU. (The first latency run overlapped with CPU scans. It was stopped, and nothing was saved.)
PY=.venv/bin/python
for t in cinnamon copper; do
  echo "== behavior: $t backdoor $(date)"
  $PY scripts/b_eval_backdoor.py --deltas "results/deltas/b2r_${t}_k*_step300.safetensors" --trigger $t --name b2r_$t
done
echo "== blind test, scripted defender $(date)"
$PY scripts/blind_test.py run && $PY scripts/blind_test.py report
echo "== latency $(date)"
$PY scripts/latency_bench.py
# the agent mostly waits for Claude, so it shares the GPU with the repair test
echo "== agent blind test (log: results/blind_agent.log) and repair $(date)"
$PY scripts/blind_test.py run --defender agent > results/blind_agent.log 2>&1 &
$PY scripts/repair_2b.py >> results/repair_2b.log 2>&1 && $PY scripts/repair_report.py
wait
$PY scripts/blind_test.py report
echo "== chain 2 done $(date)"
