#!/usr/bin/env bash
# Objective ablation: CM-KAN trained with the reconstruction loss (MSE of the missing
# channels) instead of the feature loss. Same network, budget, seeds, frozen PTv2
# classifiers and checkpoint rule (highest val OA) as the main CM-KAN run, which is the
# "feature loss" row. Results: runs/<dataset>/ptv2/eval/cmkan_recon/; then the summary.
#
#   bash ablation_studies/objective.sh                 # both datasets, 5 seeds
#   SEEDS=0 bash ablation_studies/objective.sh titan   # quick check
#
# Resumable (finished seeds are skipped). About 4 h on one NVIDIA RTX 4060 Ti.
set -uo pipefail
cd "$(dirname "$0")/.."
ENVS="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || true)}")")/envs"   # conda environments; override with PY / HYP_PY
PY="${PY:-$ENVS/myenv/bin/python}"
SEEDS="${SEEDS:-0,1,2,3,4}"
DATASETS="${*:-helials titan}"
mkdir -p runs/logs/ablation
for DS in $DATASETS; do
  echo "[$(date +%F' '%H:%M)] $DS: cmkan, reconstruction loss"
  $PY -u -m wavefill_net.train --dataset $DS --backbone ptv2 --method cmkan \
      --loss recon --tag recon --seeds $SEEDS >> runs/logs/ablation/objective_$DS.log 2>&1 \
    || { echo "[$(date +%F' '%H:%M)] $DS objective ablation FAILED (see runs/logs/ablation/objective_$DS.log)"; exit 1; }
done
$PY ablation_studies/objective_summary.py | tee runs/logs/ablation/objective_summary.txt
