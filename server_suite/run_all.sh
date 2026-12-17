#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=envs/specsweep/bin/python
export PYTHONDONTWRITEBYTECODE=1
rc=0
"$PY" -u server_suite/run_matrix.py --phase all --resume "$@" || rc=$?
"$PY" server_suite/aggregate_results.py --require-all
exit "$rc"
