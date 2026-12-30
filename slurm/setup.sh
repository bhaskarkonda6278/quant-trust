#!/bin/bash
# Run once on the login node, from the project folder:  bash slurm/setup.sh
set -e
df -h "$HOME"
python3 -m venv .venv
source .venv/bin/activate
pip install -q --upgrade pip
pip install -q -r requirements.txt
python -m pytest -q -p no:cacheprovider
python prepare.py
for m in Qwen/Qwen2.5-7B-Instruct microsoft/Phi-3.5-mini-instruct unitary/toxic-bert; do
  python -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1])" "$m"
done
mkdir -p logs
touch .setup_done
echo "setup finished"
