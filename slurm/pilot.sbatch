#!/bin/bash
#SBATCH --job-name=qtpilot
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -e
source .venv/bin/activate
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
M=Qwen/Qwen2.5-7B-Instruct
python run.py calibrate --model $M --out pilot
for c in fp w8a8 w4a8; do
  python run.py eval --model $M --condition $c --limit 32 --out pilot
done
python score.py --results pilot
python analyze.py --results pilot
