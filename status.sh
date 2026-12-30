#!/bin/bash
# Prints queue, logs, finished files and any results.
cd "$(dirname "$0")" || exit 1
echo "===== jobs"; squeue -u "$USER" -o "%i | %j | %T | %M | %b | %R"
echo "===== past jobs"; sacct -X -u "$USER" --name=qtpilot,qtrust,qtscore -o JobID,JobName,State,Elapsed 2>/dev/null | tail -12
for f in logs/*.out; do [ -e "$f" ] && { echo "--- $f"; tail -n 15 "$f"; }; done
echo "===== result files"; ls pilot/*/ results/*/ 2>/dev/null
for f in pilot/summary.csv results/summary.csv results/bbq.csv; do [ -f "$f" ] && { echo "===== $f"; cat "$f"; }; done
echo "===== disk"; df -h "$HOME" | tail -1
echo DONE
