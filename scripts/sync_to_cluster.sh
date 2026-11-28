#!/usr/bin/env bash
set -euo pipefail

# Sync local source code and configs to soc-cluster (excludes venv, secrets, and large artifacts)
rsync -avz --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude '__pycache__/' \
  --exclude '*.egg-info/' \
  --exclude '.env' \
  --exclude '.env.*' \
  --exclude 'runs/' \
  --exclude 'traces/' \
  --exclude 'logs/' \
  --exclude 'artifacts/' \
  --exclude 'model_inputs/' \
  --exclude '*.npy' \
  --exclude '*.pth' \
  --exclude '*.pt' \
  --exclude '*.onnx' \
  --exclude '*.mp4' \
  --exclude '.DS_Store' \
  ./ soc-cluster:~/projects/hebbian-hackathon/
