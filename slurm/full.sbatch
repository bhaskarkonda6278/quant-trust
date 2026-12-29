#!/bin/bash
#SBATCH --job-name=qtrust
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x-%A_%a.out
# Finished files are skipped, so it is safe to submit again after a time limit.
set -e
source .venv/bin/activate
export HF_HUB_OFFLINE=1
MODELS=(Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
[ -f "results/$(basename $M)/alpha.json" ] || python run.py calibrate --model $M
for c in fp w8 w4 a8 w8a8 w4a8 w4plain; do
  python run.py eval --model $M --condition $c
done
