#!/usr/bin/env bash
#
# Builds the public 0.479 notebook with this repository's layers (public/build.py), pushes it as a new version of
# KERNEL, waits for the commit run, saves the layers' reports from its output under submit_logs/public/, and submits
# that version unless --no-submit is given. Every step is logged to a timestamped file in submit_logs/public/.
#
# Usage: bash scripts/submit_public.sh "message" LAYER [LAYER ...] [--pre LAYER ...] [--patches NAME ...] [--no-submit]
# Environment: KAGGLE_CONFIG_DIR names the directory of kaggle.json when it is not ~/.kaggle; TITLE the kernel's title
# (default "casmi26 public base layers"; its slug names the kernel).

set -euo pipefail

readonly COMPETITION="enveda-CASMI26-molecule-id-mass-spectra"
readonly TITLE="${TITLE:-casmi26 public base layers}"
readonly KERNEL="turhantas/${TITLE// /-}"
readonly POLL_SECONDS=30
readonly STATUS_FAILURES=10
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly KERNEL_DIR="${REPO_ROOT}/build/${TITLE// /-}"
readonly LOG_DIR="${REPO_ROOT}/submit_logs/public"

log() {
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*"
}

wait_for_run() {
  local status failures=0
  while sleep "${POLL_SECONDS}"; do
    if ! status="$(kaggle kernels status "${KERNEL}" 2>&1)" || [[ "${status}" != *KernelWorkerStatus* ]]; then
      failures=$((failures + 1))
      log "No status from Kaggle (${failures} of ${STATUS_FAILURES}): ${status}"
      (( failures < STATUS_FAILURES )) && continue
      return 1
    fi
    failures=0
    log "${status}"
    case "${status}" in
      *KernelWorkerStatus.QUEUED* | *KernelWorkerStatus.RUNNING*) ;;
      *KernelWorkerStatus.COMPLETE*) return 0 ;;
      *) return 1 ;;
    esac
  done
}

main() {
  local message="$1"; shift
  local submit=1 layers=() pre=() patches=() version reply out mode=layers
  for arg in "$@"; do
    case "${arg}" in
      --no-submit) submit=0 ;;
      --pre) mode=pre ;;
      --patches) mode=patches ;;
      *) if [[ "${mode}" == pre ]]; then pre+=("${arg}"); elif [[ "${mode}" == patches ]]; then patches+=("${arg}"); else layers+=("${arg}"); fi ;;
    esac
  done
  log "Building ${KERNEL} with layers: ${layers[*]}; pre: ${pre[*]:-none}; patches: ${patches[*]:-none}"
  python3 "${REPO_ROOT}/public/build.py" "${KERNEL_DIR}" --title "${TITLE}" --layers "${layers[@]}" \
    ${pre[@]:+--pre "${pre[@]}"} ${patches[@]:+--patches "${patches[@]}"}
  reply="$(kaggle kernels push --path "${KERNEL_DIR}")"
  log "${reply}"
  [[ "${reply}" =~ Kernel\ version\ ([0-9]+)\ successfully\ pushed ]] || { log "Push failed"; return 1; }
  version="${BASH_REMATCH[1]}"
  log "Waiting for version ${version} of ${KERNEL}."
  if ! wait_for_run; then
    log "Version ${version} did not run to completion; not submitting."
    return 1
  fi
  out="${LOG_DIR}/${TITLE// /-}-v${version}-output"
  mkdir -p "${out}"
  kaggle kernels output "${KERNEL}" -p "${out}" --file-pattern '^(ours/.*|submission\.csv|merge_report\.json|spectral_parallax_report\.json|.*\.log|pc_lists\.json)$' -o -q || true
  log "Saved the run's reports in ${out}:"
  ls -la "${out}" "${out}/ours" 2>/dev/null || true
  [[ -f "${out}/ours/report.json" ]] && cat "${out}/ours/report.json"
  if (( submit )); then
    kaggle competitions submit "${COMPETITION}" --kernel "${KERNEL}" --version "${version}" \
      --file submission.csv --message "${message} (v${version})"
    log "Submitted version ${version}: ${message}"
  fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  mkdir -p "${LOG_DIR}"
  main "$@" 2>&1 | tee "${LOG_DIR}/$(date -u +%Y%m%dT%H%M%SZ)-submit.log"
fi
