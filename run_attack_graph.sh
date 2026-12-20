#!/usr/bin/env bash
# Experiment 2: detect attacks, reconstruct and compress them (Table V).
#
#   bash run_attack_graph.sh                 TRACE, THEIA, CADETS and the three OpTC hosts
#   bash run_attack_graph.sh theia           one dataset
#
# Needs the graphs and models of run_end_to_end.sh.
# Options are passed on (see: python -m apart.investigation --help). Set PYTHON to use another interpreter.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
exec "${PYTHON:-python}" -m apart.investigation "$@"
