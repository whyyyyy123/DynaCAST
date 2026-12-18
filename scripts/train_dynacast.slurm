#!/usr/bin/env bash
#SBATCH --job-name=dynacast
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=dynacast-%j.log

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
python -m dynacast.cli --config configs/dynacast-delivery.yaml --output-dir "${RUN_OUTPUT:-outputs/dynacast}"
