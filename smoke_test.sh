#!/usr/bin/env bash
# Every stage at a tiny budget (seed 0) in a scratch folder; runs/ is not touched.
#   bash smoke_test.sh helials                    # into a new temporary folder
#   bash smoke_test.sh titan /tmp/wavefill_smoke  # into this folder
#   BACKBONES=ptv2 bash smoke_test.sh helials     # one backbone (default: ptv2 dgcnn)
set -euo pipefail
cd "$(dirname "$0")"
DS=${1:?usage: smoke_test.sh <dataset> [scratch folder]}
export BENCH_RUNS=${2:-$(mktemp -d)}
echo "smoke test of $DS -> $BENCH_RUNS"
ENVS="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda || true)}")")/envs"   # conda environments; override with PY / HYP_PY
PY="${PY:-$ENVS/myenv/bin/python}"
HYP_PY="${HYP_PY:-$ENVS/hyperimpute/bin/python}"
HYP="env PYTHONNOUSERSITE=1 $HYP_PY -s"
BACKBONES="${BACKBONES:-ptv2 dgcnn}"
q() { echo "== $*"; "$@" 2>&1 | grep -v -i "warn\|IntTensor" | tail -3; }
for BB in $BACKBONES; do         # everything that uses a classifier, per backbone
  B="--dataset $DS --backbone $BB --seeds 0"
  q $PY -u train_classifiers.py $B --method full --epochs 1
  for M in cmkan fastkan cmrelukan relukan mlp; do
    q $PY -u -m wavefill_net.train $B --method $M --epochs 1
  done
  for M in moddrop dgd; do
    q $PY -u -m baselines.robust_classifiers $B --method $M --epochs 1
  done
  q $PY -u train_classifiers.py $B --method retrained --epochs 1
  q $PY -u -m baselines.remasker $B --steps 200       # trained once, reused by the next backbone
done
for M in zero mean linear knn; do  # fills: once, shared by every backbone
  q $PY -u -m baselines.classical_fill --dataset $DS --fill $M --seeds 0
done
q $HYP -u -m baselines.hyperimpute_fill --dataset $DS --seeds 0 --train-rows 5000 --debug-n-test 3
q $PY -u -m baselines.diffputer_fill --dataset $DS --max-steps 200 --sampling 1x1 --seeds 0 --debug-n-test 3
q $PY report_preprocessing.py --dataset $DS
for BB in $BACKBONES; do
  for M in zero mean linear knn; do
    q $PY -u -m baselines.classical_fill --dataset $DS --backbone $BB --eval $M --seeds 0
  done
  q $PY -u timing.py --dataset $DS --backbone $BB --trees 128
  q $PY make_tables.py --dataset $DS --backbone $BB --any-budget
done
