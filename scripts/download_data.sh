#!/usr/bin/env bash
#
# Downloads the Enveda CASMI 2026 competition data into data/raw/.
#
# The download is skipped when every file listed on Kaggle already exists
# locally with the same size and is no older than its Kaggle creation date.
#
# Usage: bash scripts/download_data.sh
# Environment:
#   DATA_DIR  Target directory (default: <repo>/data/raw).

set -euo pipefail

readonly COMPETITION="enveda-CASMI26-molecule-id-mass-spectra"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/raw}"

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

main() {
  local listing
  listing="$(remote_files)"
  if is_up_to_date "${listing}"; then
    log "Competition data in ${DATA_DIR} is up to date."
    return
  fi
  download
}

main "$@"
