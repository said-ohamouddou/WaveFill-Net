#!/usr/bin/env bash
# Context ablation: CM-FastKAN (method key cmkan) with the tree context switched off
# (cmkan_noctx: no pooled context, no grid shift, no context mixing), at the same width.
# Same feature loss, budget, seeds, frozen PTv2 classifiers and checkpoint rule (highest
# val OA) as the main run, whose cmkan and fastkan results are the other two rows.
# Results: runs/<dataset>/ptv2/eval/cmkan_noctx/; then the summary.
#
#   bash ablation_studies/context.sh                   # both datasets, 5 seeds
#   SEEDS=0 bash ablation_studies/context.sh titan     # quick check
#
# Resumable (finished seeds are skipped). About 8 h on one NVIDIA RTX 4060 Ti.
set -uo pipefail
cd "$(dirname "$0")/.."
ENVS="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || true)}")")/envs"   # conda environments; override with PY / HYP_PY
PY="${PY:-$ENVS/myenv/bin/python}"
SEEDS="${SEEDS:-0,1,2,3,4}"
DATASETS="${*:-helials titan}"
mkdir -p runs/logs/ablation
for DS in $DATASETS; do
  echo "[$(date +%F' '%H:%M)] $DS: CM-FastKAN without context"
  $PY -u -m wavefill_net.train --dataset $DS --backbone ptv2 --method cmkan_noctx \
      --seeds $SEEDS >> runs/logs/ablation/context_$DS.log 2>&1 \
    || { echo "[$(date +%F' '%H:%M)] $DS context ablation FAILED (see runs/logs/ablation/context_$DS.log)"; exit 1; }
done
$PY -m ablation_studies.context_summary | tee runs/logs/ablation/context_summary.txt
