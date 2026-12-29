#!/bin/bash
#SBATCH --job-name=qtscore
#SBATCH --partition=Teaching
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -e
source .venv/bin/activate
export HF_HUB_OFFLINE=1
python score.py
python analyze.py
