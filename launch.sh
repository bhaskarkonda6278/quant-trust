#!/bin/bash
# On the cluster login node:
#   bash launch.sh         set up (first time), then submit the short pilot
#   bash launch.sh full    submit the full run, then scoring after it
set -e
cd "$(dirname "$0")"
[ -f data/bbq.jsonl ] && [ -d .venv ] || bash slurm/setup.sh
mkdir -p logs
# Qwen2.5-7B does not fit an 11 GB card, so ask for an H200 by name.
GPU=$(sinfo -h -p Teaching -o "%G" | tr ',' '\n' | grep -io 'gpu:[a-z0-9_.-]*h200[a-z0-9_.-]*' | head -1 || true)
if [ -z "$GPU" ]; then
    echo "No H200 found on partition Teaching. Nothing submitted. GPU types listed there:"
    sinfo -h -p Teaching -o "%G %N"
    exit 1
fi
echo "using --gres=$GPU:1"
if [ "$1" = "full" ]; then
    JOB=$(sbatch --parsable --gres="$GPU:1" slurm/full.sbatch)
    sbatch --gres="$GPU:1" --dependency=afterok:"$JOB" slurm/score.sbatch
else
    sbatch --gres="$GPU:1" slurm/pilot.sbatch
fi
squeue -u "$USER" -o "%i | %j | %T | %M | %R"
