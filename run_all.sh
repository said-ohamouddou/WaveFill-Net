#!/usr/bin/env bash
# Every method, dataset and backbone, 5 seeds (seed s = split s + torch seed s): main
# results first, then DiffPuter.
#
#   bash run_all.sh                       # both datasets
#   bash run_all.sh titan                 # one dataset
#   SEEDS=0 bash run_all.sh               # one seed
#   PY=... HYP_PY=... bash run_all.sh     # python of the myenv / hyperimpute envs
#   DIFFPUTER=0 bash run_all.sh           # without DiffPuter
#   BACKBONES=ptv2 bash run_all.sh        # one backbone (default: ptv2 dgcnn)
#
# Resumable: finished runs are skipped and interrupted ones continue. A failing stage is
# listed in runs/logs/FAILED and the others go on. Logs: runs/logs/<dataset>/.
set -uo pipefail
cd "$(dirname "$0")"
ENVS="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || true)}")")/envs"   # conda environments; override with PY / HYP_PY
PY="${PY:-$ENVS/myenv/bin/python}"
HYP_PY="${HYP_PY:-$ENVS/hyperimpute/bin/python}"
HYP="env PYTHONNOUSERSITE=1 $HYP_PY -s"          # no ~/.local packages in that env
DATASETS="${*:-helials titan}"
SEEDS="${SEEDS:-0,1,2,3,4}"
DIFFPUTER="${DIFFPUTER:-1}"
BACKBONES="${BACKBONES:-ptv2 dgcnn}"   # classifier backbones (ptv2, dgcnn, pointnet)
mkdir -p runs/logs
FAILED=runs/logs/FAILED

# split and prepared data (both deterministic; skipped when present)
$PY make_split.py > runs/logs/make_split.log 2>&1 || { echo "make_split failed"; exit 1; }
[ -f data/titan/npy/metadata.json ] || $PY -u -m data_prep.prepare_titan > runs/logs/prep_titan.log 2>&1
[ -f data/helials/npy_benchmark/metadata.json ] || echo "data/helials/npy_benchmark missing: see README (Data)"

run() {   # run LOG CMD...: log to runs/logs/$DS/LOG.log; on failure note it and carry on
  local log=$1; shift
  mkdir -p "$(dirname "runs/logs/$DS/$log")"
  echo "[$(date +%F' '%H:%M)] $DS: $*"
  "$@" >> "runs/logs/$DS/$log.log" 2>&1 || { echo "[$(date +%F' '%H:%M)] $DS $log FAILED" | tee -a $FAILED; return 1; }
}

timing_and_tables() {   # BB; machine idle: nothing else of this run is working now
  run $BB/timing $PY -u timing.py --dataset $DS --backbone $BB
  run $BB/tables $PY make_tables.py --dataset $DS --backbone $BB
}

classifier_stages() {   # BB: everything trained through a classifier of backbone BB
  local B="--dataset $DS --backbone $BB --seeds $SEEDS"
  # 1. frozen classifiers (everything below depends on them)
  run $BB/full $PY -u train_classifiers.py $B --method full || return 1
  # 2. WaveFill-Net family
  for M in cmkan fastkan cmrelukan relukan mlp; do
    run $BB/imp_$M $PY -u -m wavefill_net.train $B --method $M
  done
  # 3. robust classifiers and the retrained upper bound
  for M in moddrop dgd; do
    run $BB/cls_$M $PY -u -m baselines.robust_classifiers $B --method $M
  done
  run $BB/cls_retrained $PY -u train_classifiers.py $B --method retrained
  # 4. ReMasker: trained once (first backbone), then only tested through this classifier
  run $BB/remasker $PY -u -m baselines.remasker $B
}

main_results() {   # every method except DiffPuter, for every backbone
  # CPU imputers run in the background (classifier-independent)
  (
    for M in zero mean linear knn missforest; do
      run fill_$M $PY -u -m baselines.classical_fill --dataset $DS --fill $M --seeds $SEEDS
    done
    run fill_hyperimpute $HYP -u -m baselines.hyperimpute_fill --dataset $DS --seeds $SEEDS
  ) &
  local cpu_pid=$!
  for BB in $BACKBONES; do classifier_stages; done     # GPU, one after another
  wait $cpu_pid
  run preprocessing_fill $PY report_preprocessing.py --dataset $DS
  for BB in $BACKBONES; do
    # classify every pre-computed fill with its seed's classifier
    for M in zero mean linear knn missforest hyperimpute; do
      run $BB/eval_$M $PY -u -m baselines.classical_fill --dataset $DS --backbone $BB --eval $M --seeds $SEEDS
    done
    timing_and_tables
    echo "[$(date +%F' '%H:%M)] $DS $BB main results -> runs/$DS/$BB/tables/"
  done
}

diffputer() {   # DiffPuter (once), then per backbone: test, timing and tables with its row
  run fill_diffputer $PY -u -m baselines.diffputer_fill --dataset $DS --seeds $SEEDS || return 1
  for BB in $BACKBONES; do
    run $BB/eval_diffputer $PY -u -m baselines.classical_fill --dataset $DS --backbone $BB --eval diffputer --seeds $SEEDS
    timing_and_tables
    echo "[$(date +%F' '%H:%M)] $DS $BB with DiffPuter -> runs/$DS/$BB/tables/"
  done
}

for DS in $DATASETS; do main_results; done
if [ "$DIFFPUTER" = 1 ]; then
  for DS in $DATASETS; do diffputer; done
fi

if [ -s $FAILED ]; then echo "some stages failed:"; cat $FAILED; exit 1; fi
