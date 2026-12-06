#!/usr/bin/env bash
# run_all.sh for HeliALS only (e.g. one dataset per machine; copy runs/helials/ back).
# Takes the same variables as run_all.sh.
#   bash run_helials.sh
#   PY=/path/to/envs/myenv/bin/python HYP_PY=/path/to/envs/hyperimpute/bin/python bash run_helials.sh
exec bash "$(dirname "$0")/run_all.sh" helials
