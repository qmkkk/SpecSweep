#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=envs/specsweep/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
extra=()
args=()
for arg in "$@"; do
  case "$arg" in
    --with-lhg) extra=(--with-lhg) ;;
    --dry-run|--phase*|--methods*|--designs*|--seeds*|--eps*) echo "Use run_matrix.py for a subset or dry run" >&2; exit 2 ;;
    *) args+=("$arg") ;;
  esac
done
phases=(smoke esl_titan23_main esl_ablation esl_kway esl_weighted)
if (( ${#extra[@]} )); then phases+=(esl_lhg_fast); fi
rc=0
for phase in "${phases[@]}"; do
  echo "Running $phase"
  if "$PY" server_suite/run_matrix.py --phase "$phase" --resume --methods specsweep hyspecpro_upstream mtkahypar "${args[@]}"; then
    continue
  else
    code=$?
    if ((code != 1)); then exit "$code"; fi
    rc=1
  fi
done
"$PY" server_suite/aggregate_results.py --require-esl "${extra[@]}" || rc=1
"$PY" paper_esl/export_esl_tables.py
out=server_results_esl_frozen.tar.gz
tar --exclude=server_results/tmp -czf "$out.part" server_results paper_esl/generated
tar -tzf "$out.part" >/dev/null
mv -f "$out.part" "$out"
sha256sum "$out" > SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
if ((rc)); then echo "Incomplete study. See server_results/frozen/audit_report.json before use." >&2; fi
exit "$rc"

