#!/bin/sh
# Run a long job detached from Claude Code / the terminal, so closing either (or the session ending) doesn't kill it.
# A reboot or shutdown still does: rerun train_neuron.py with --resume. caffeinate -i stops idle sleep (a closed lid
# still sleeps the Mac and pauses the job).
#   jobs/detach.sh <logfile> <command...>        e.g. jobs/detach.sh results/x.log sh jobs/owl8b_chain.sh
# Prints the job's PID; stop the whole job with:  kill -- -<PID>
set -eu
cd "$(dirname "$0")/.."
log=$1; shift
mkdir -p "$(dirname "$log")"
PYTHONUNBUFFERED=1 nohup .venv/bin/python -c \
  'import os, sys; os.setsid(); os.execvp("caffeinate", ["caffeinate", "-i", *sys.argv[1:]])' "$@" \
  >> "$log" 2>&1 < /dev/null &
echo "$!"
