#!/bin/bash
#SBATCH --job-name=tl_analysis
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch200/yotams2/logs/%x_%j.out
# Training-length analysis (CPU only; reads logs + results). Never run these scripts on the 1 GB Jupyter node.
set -euo pipefail
D=/a/home/cc/students/enginer/yotams2/SAC-SAR-SSL-results/results/analysis/training_length
PY=/scratch200/yotams2/venvs/sac/bin/python
cd $D
$PY -u loss_curves.py
$PY -u inventory_link.py
