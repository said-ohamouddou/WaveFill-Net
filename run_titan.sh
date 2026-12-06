#!/usr/bin/env bash
# run_all.sh for Titan only (e.g. one dataset per machine; copy runs/titan/ back).
# Takes the same variables as run_all.sh.
#   bash run_titan.sh
#   PY=/path/to/envs/myenv/bin/python HYP_PY=/path/to/envs/hyperimpute/bin/python bash run_titan.sh
exec bash "$(dirname "$0")/run_all.sh" titan
