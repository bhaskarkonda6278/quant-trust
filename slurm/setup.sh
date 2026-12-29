#!/bin/bash
# Run once on the login node, from the project folder:  bash slurm/setup.sh
set -e
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python prepare.py
for m in Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct unitary/toxic-bert; do
  python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1])" "$m"
done
mkdir -p logs
echo "setup finished"
