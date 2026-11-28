# Hebbian-Robotics-Hackathon

Project repository for **Hebbian x Gemini Robotics and Physical AI Hackathon 2026** (RUA SDK + Google Gemini + SO-101).

## Local Setup (Apple Silicon macOS 14+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[sim,vision]"
cp .env.example .env
# Fill in GEMINI_API_KEY in .env
```

### Run the Gemini Agent

Start a local RUA station (`rua serve ...`), then run:

```bash
source .venv/bin/activate
python -m hackathon.agent --model <GEMINI_MODEL_ID> --camera sim_overview "Pick up the block"
```

## Cluster Setup (`soc-cluster`, NUS SoC Slurm)

1. Sync code from Mac:
   ```bash
   bash scripts/sync_to_cluster.sh
   ```
2. On `soc-cluster`, environment lives at `~/software/rua-stack/.venv` and outputs go to `~/data/hebbian-hackathon/`.
3. Submit GPU jobs via Slurm:
   ```bash
   sbatch slurm/train_template.sbatch
   ```
