#!/usr/bin/env bash
#SBATCH --job-name=hebbian-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/home/x/xiaox/data/hebbian-hackathon/logs/%x-%j.out
#SBATCH --error=/home/x/xiaox/data/hebbian-hackathon/logs/%x-%j.err

set -euo pipefail

export MUJOCO_GL=egl
export PROJECT_DIR="$HOME/projects/hebbian-hackathon"
export DATA_DIR="$HOME/data/hebbian-hackathon"

source "$HOME/software/rua-stack/.venv/bin/activate"
cd "$PROJECT_DIR"

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | GPU:"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# Replace with your training / fine-tuning / headless MuJoCo rollout command:
python -c "import torch, mujoco, hebbian_rua; print('OK:', torch.__version__, torch.cuda.is_available(), mujoco.__version__)"
