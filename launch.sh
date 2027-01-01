#!/bin/bash
# On the cluster login node:  bash launch.sh
# Sets up (first time), then queues: short test -> full run (only if the test passes) -> scoring.
# Running it again while jobs are queued only reports.
set -e
cd "$(dirname "$0")"
mkdir -p logs
if [ -n "$(squeue -h -u "$USER" -n qtpilot,qtrust,qtscore)" ]; then
    echo "Jobs are already queued or running, nothing new submitted."
    bash status.sh
    exit 0
fi
[ -f .setup_done ] || bash slurm/setup.sh
# Qwen2.5-7B does not fit an 11 GB card, so ask for an H200 by name.
LIST=$(sinfo -h -p Teaching -o "%G" | tr ',' '\n' | grep -io 'gpu:[a-z0-9_.-]*h200[a-z0-9_.-]*' || true)
# a 71 GB slice is enough and usually queues less than a whole card
GPU=$( { grep 'h200_3g' <<< "$LIST"; echo "$LIST"; } | head -1)
if [ -z "$GPU" ]; then
    echo "No H200 found on partition Teaching. Nothing submitted. GPU types listed there:"
    sinfo -h -p Teaching -o "%G %N"
    exit 1
fi
echo "using --gres=$GPU:1"
PILOT=$(sbatch --parsable --gres="$GPU:1" slurm/pilot.sbatch)
FULL=$(sbatch --parsable --gres="$GPU:1" --dependency=afterok:"$PILOT" --kill-on-invalid-dep=yes slurm/full.sbatch)
# score whatever finished, even if one model failed
SCORE=$(sbatch --parsable --gres="$GPU:1" --dependency=afterany:"$FULL" slurm/score.sbatch)
echo "submitted: test $PILOT, full run $FULL, scoring $SCORE"
squeue -u "$USER" -o "%i | %j | %T | %M | %R"
echo DONE
