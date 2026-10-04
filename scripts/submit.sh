#!/usr/bin/env bash
#
# Submits main.py to the Enveda CASMI 2026 competition as the Kaggle notebook
# KERNEL, stopping at the first step that fails:
#   1. The competition data in data/raw/ must be up to date: every file listed
#      on Kaggle is there with the same size and no older than its Kaggle
#      creation date. If not, it is downloaded and the script stops before
#      pushing, so main.py can be checked on the new data first.
#   2. main.py is pushed as a new notebook version, which must run to
#      completion on Kaggle.
#   3. That version is submitted, described by main.py's latest commit.
#
# Usage: bash scripts/submit.sh
# Environment:
#   DATA_DIR  Target directory (default: <repo>/data/raw).

set -euo pipefail

readonly COMPETITION="enveda-CASMI26-molecule-id-mass-spectra"
readonly KERNEL="turhantas/casmi26-mass-shortlist-baseline"
readonly RDKIT_WHEELS="metric/rdkit-2026-3-3-wheel"  # the competition metric's RDKit, for Kaggle's image lacks it
readonly POLL_SECONDS=15
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/raw}"
readonly KERNEL_DIR="${REPO_ROOT}/build/kernel"

#######################################
# Prints a message prefixed with the date and time.
#######################################
log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

#######################################
# Lists the competition files on Kaggle.
# Outputs:
#   One "name,size,creationDate" line per file, dates in UTC.
#######################################
remote_files() {
  kaggle competitions files "${COMPETITION}" --csv --quiet | tail -n +2 | tr -d '\r'
}

#######################################
# Checks the local data against a remote listing.
# Arguments:
#   Listing as printed by remote_files.
# Returns:
#   0 if every listed file is in DATA_DIR with the remote size and is no older
#   than its remote creation date, 1 otherwise.
#######################################
is_up_to_date() {
  local name size created path
  [[ -n "$1" ]] || return 1
  while IFS=, read -r name size created; do
    path="${DATA_DIR}/${name}"
    [[ -f "${path}" ]] || return 1
    (( $(stat -c %s "${path}") == size )) || return 1
    (( $(stat -c %Y "${path}") >= $(date -ud "${created}" +%s) )) || return 1
  done <<< "$1"
}

#######################################
# Downloads the competition data and extracts it into DATA_DIR.
#######################################
download() {
  mkdir -p "${DATA_DIR}"
  kaggle competitions download "${COMPETITION}" --path "${DATA_DIR}"
  log "Extracting ${COMPETITION}.zip into ${DATA_DIR}"
  python3 -m zipfile --extract "${DATA_DIR}/${COMPETITION}.zip" "${DATA_DIR}"
  rm "${DATA_DIR}/${COMPETITION}.zip"
}

#######################################
# Stages main.py in KERNEL_DIR as the single cell of KERNEL's notebook, with
# internet off and the competition data attached as Kaggle requires, and the
# RDKIT_WHEELS dataset attached for main.py to install RDKit from.
#######################################
stage_kernel() {
  mkdir -p "${KERNEL_DIR}"
  python3 - "${REPO_ROOT}/main.py" > "${KERNEL_DIR}/main.ipynb" <<'PYTHON'
import json, sys
source = open(sys.argv[1]).read()
cell = {"cell_type": "code", "id": "main", "execution_count": None, "metadata": {}, "outputs": [], "source": source}
kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
json.dump({"cells": [cell], "metadata": {"kernelspec": kernelspec}, "nbformat": 4, "nbformat_minor": 5}, sys.stdout)
PYTHON
  cat > "${KERNEL_DIR}/kernel-metadata.json" <<JSON
{
  "id": "${KERNEL}",
  "title": "${KERNEL#*/}",
  "code_file": "main.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": false,
  "enable_internet": false,
  "dataset_sources": ["${RDKIT_WHEELS}"],
  "competition_sources": ["${COMPETITION}"]
}
JSON
}

#######################################
# Pushes KERNEL_DIR as a new version of KERNEL, which Kaggle then runs.
# Outputs:
#   The new version number; Kaggle's reply goes to stderr.
# Returns:
#   1 if Kaggle did not accept the push.
#######################################
push_kernel() {
  local reply pushed='Kernel version ([0-9]+) successfully pushed'
  reply="$(kaggle kernels push --path "${KERNEL_DIR}")"
  log "${reply}" >&2
  [[ "${reply}" =~ ${pushed} ]] && echo "${BASH_REMATCH[1]}"
}

#######################################
# Waits for the run of KERNEL's latest version to end, logging its status.
# Returns:
#   0 if the run completed, 1 if it failed or was cancelled.
#######################################
wait_for_run() {
  local status
  while sleep "${POLL_SECONDS}"; do
    status="$(kaggle kernels status "${KERNEL}")"
    log "${status}"
    case "${status}" in
      *KernelWorkerStatus.QUEUED* | *KernelWorkerStatus.RUNNING*) ;;
      *KernelWorkerStatus.COMPLETE*) return 0 ;;
      *) return 1 ;;
    esac
  done
}

main() {
  local listing version
  listing="$(remote_files)"
  if ! is_up_to_date "${listing}"; then
    download
    log "Stopping before the push: check main.py on the new data, then rerun."
    return 1
  fi
  log "Competition data in ${DATA_DIR} is up to date."
  stage_kernel
  version="$(push_kernel)"
  log "Waiting for version ${version} of ${KERNEL} to run on Kaggle."
  if ! wait_for_run; then
    log "Stopping before the submission: version ${version} did not run to completion."
    return 1
  fi
  kaggle competitions submit "${COMPETITION}" --kernel "${KERNEL}" --version "${version}" \
    --file submission.csv --message "$(git -C "${REPO_ROOT}" log -1 --format='%h %s' -- main.py)"
}

main "$@"
