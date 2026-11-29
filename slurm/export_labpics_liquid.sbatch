#!/usr/bin/env bash
#SBATCH --job-name=labpics-export
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/home/x/xiaox/data/hebbian-hackathon/logs/%x-%j.out
#SBATCH --error=/home/x/xiaox/data/hebbian-hackathon/logs/%x-%j.err

set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PROJECT_DIR="$HOME/projects/hebbian-hackathon"
export DATA_DIR="$HOME/data/hebbian-hackathon"
export TORCH_HOME="$DATA_DIR/torch_cache"

mkdir -p "$DATA_DIR/logs" "$DATA_DIR/artifacts/labpics_liquid"

source "$HOME/software/rua-stack/.venv/bin/activate"
cd "$PROJECT_DIR"

echo "=== Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/train_labpics_liquid.py \
  --data-dir "$DATA_DIR/datasets/labpics_medical" \
  --out-dir "$DATA_DIR/artifacts/labpics_liquid" \
  --epochs 28 \
  --batch-size 24 \
  --input-size 256 \
  --export-only \
  --history-log "$DATA_DIR/logs/labpics-liquid-1220673.out"
