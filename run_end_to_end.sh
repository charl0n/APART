#!/usr/bin/env bash
# Experiment 1: download the audit logs, build and decouple the graphs, train, evaluate
# (Table IV) and measure the throughput (Table VI).
#
#   bash run_end_to_end.sh                 all datasets
#   bash run_end_to_end.sh trace optc      selected datasets
#
# Datasets: trace theia cadets fivedirections optc_0051 optc_0201 optc_0501 streamspot
# Groups:   optc all
# Options are passed on (see: python -m apart end-to-end --help). Set PYTHON to use another interpreter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m apart end-to-end "$@"
