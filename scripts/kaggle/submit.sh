#!/usr/bin/env bash
#
# Submits pipeline.py to the Enveda CASMI 2026 competition as the Kaggle notebook
# KERNEL, stopping at the first step that fails:
#   1. The competition data in data/raw/ must be up to date: every file listed
#      on Kaggle is there with the same size and no older than its Kaggle
#      creation date. If not, it is downloaded and the script stops before
#      pushing, so pipeline.py can be checked on the new data first.
#   2. pipeline.py is pushed as a new notebook version, which must run to
#      completion on Kaggle.
#   3. That version is submitted, described by pipeline.py's latest commit.
#
# Usage: bash scripts/kaggle/submit.sh [--stage-only]
# Environment:
#   DATA_DIR  Target directory (default: <repo>/data/raw).
#   KERNEL_DIR  Staged notebook directory (default: <repo>/build/kernel).
#   RANKER_DIR  Selected policy/model directory (default: DATA_DIR/../cache/reranker).
#   MESSAGE  The submission's description (default: pipeline.py's latest commit), for a candidate not yet committed.
#   KERNEL  The notebook to push (default: turhantas/casmi26-mass-shortlist-baseline); another lets a candidate's
#     check run overlap the previous candidate's.
# --stage-only builds the offline notebook without downloading or submitting.

set -euo pipefail

readonly COMPETITION="enveda-CASMI26-molecule-id-mass-spectra"
readonly KERNEL="${KERNEL:-turhantas/casmi26-mass-shortlist-baseline}"  # a candidate may run under a kernel of its own
readonly RDKIT_WHEELS="metric/rdkit-2026-3-3-wheel"  # the competition metric's RDKit, for Kaggle's image lacks it
readonly PUBCHEM="dmitriigluzdov/casmi26-pubchem-popularity-prior"  # the PubChem structures main._documented guesses
readonly FPNET_MODEL="dmitriigluzdov/casmi26-fold-safe-fpnet"  # main._fingerprinted's FPNet
readonly FPNET_POOL="ahmedberatozer/casmi26-v2-pool"  # the structures and fingerprints it ranks
readonly POOL_RANKER="turhantas/casmi26-pool-ranker"  # main._pool_ranker's LightGBM ranker of them (private)
readonly ANALOG_LIBRARY="turhantas/casmi26-analog-library"  # main._analog_library's cut train spectra (private)
readonly FPNET_FULL="ahmedberatozer/casmi26-fpnet-full1"  # main.FPNET_EXTRA's FPNet, trained on all of train
readonly SPEC2MOL="dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets"  # main.SPEC2MOL's model
readonly NP_PRIOR="turhantas/casmi26-np-prior"  # main.NP_PRIOR's natural-product prior (private)
readonly ISOMER_RANKER="turhantas/casmi26-isomer-ranker"  # main.ISOMER_RANKER's model (private)
readonly NP_KNOWLEDGE="dmitriigluzdov/casmi26-natural-product-knowledge-table"  # main.POOL_LOTUS's LOTUS references
readonly EXTLIB="takumuhata/casmi26-extlib"  # main.EXTERNAL_LIBRARY's public spectra
readonly EXTLIB_CONFLICTS="turhantas/casmi26-external-conflicts"  # main.EXTERNAL_CONFLICTS' list (private)
readonly ICEBERG="ahmedberatozer/casmi26-iceberg"  # main.SIMULATORS' first forward model and its runner
readonly GLACIER="ahmedberatozer/casmi26-glacier"  # and its second
readonly V4B_MODELS="ahmedberatozer/casmi26-v4b-models"  # main.ENGINE_V4B's engine, run by casmi26/v4b_runner.py
# The image the notebook runs on, pinned: the simulators' runners install an RDKit built for its Python 3.12, which
# Kaggle's latest image (Python 3.13) cannot install; the public pipelines pin the same one.
readonly DOCKER_IMAGE="gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
readonly POLL_SECONDS=15
readonly STATUS_FAILURES=10  # consecutive failed status checks (no answer from Kaggle) after which the wait gives up
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT
readonly DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/raw}"
readonly KERNEL_DIR="${KERNEL_DIR:-${REPO_ROOT}/build/kernel}"
readonly RANKER_DIR="${RANKER_DIR:-${DATA_DIR}/../cache/reranker}"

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
# Stages pipeline.py and its local modules as an offline notebook, with the
# selected policy and (only when selected) model embedded byte for byte,
# and the train sources main._cached_train_sources cached, xz-packed, which
# the de novo guesses' formula rules read their calibration folds from.
# Files are lzma-packed to stay below Kaggle's push limit. The first cell
# restores them into Kaggle's working directory; the next runs pipeline.py,
# whose RDKit installation precedes local module imports.
#######################################
stage_kernel() {
  mkdir -p "${KERNEL_DIR}"
  python3 - "${REPO_ROOT}" "${RANKER_DIR}" "${DATA_DIR}" > "${KERNEL_DIR}/main.ipynb" <<'PYTHON'
import base64
import io
import json
import lzma
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

root, ranker_dir, data_dir = map(Path, sys.argv[1:])
MODULES = ("casmi26/__init__.py", "casmi26/pipeline.py", "casmi26/reranker.py", "casmi26/spectral_features.py",
           "casmi26/formula_from_mass.py", "casmi26/formula_from_spectrum.py", "casmi26/formula_lists.py",
           "casmi26/formula_scoring.py", "casmi26/denovo.py", "casmi26/v4b_runner.py")
files = {name: (root / name).read_bytes() for name in MODULES}
cached = sorted((data_dir.parent / "cache/train_sources").glob("*.npy"), key=lambda path: path.stat().st_mtime)
rows = pq.ParquetFile(data_dir / "train.parquet").metadata.num_rows
if not cached or len(np.load(cached[-1], mmap_mode="r")) != rows:
    raise SystemExit("Run the pipeline locally first: staging packs the train sources main._cached_train_sources caches")
files["train_sources.npy.xz"] = lzma.compress(cached[-1].read_bytes())
policy_path = ranker_dir / "policy.json"
if policy_path.exists():
    policy_bytes = policy_path.read_bytes()
    policy = json.loads(policy_bytes)
    files["data/cache/reranker/policy.json"] = policy_bytes
    if policy.get("method") in ("model", "model_tiebreak"):
        model_path = ranker_dir / "model.json"
        if not model_path.is_file():
            raise SystemExit(f"Selected model policy requires {model_path}; fit the ranker before staging")
        files["data/cache/reranker/model.json"] = model_path.read_bytes()

payload = {name: base64.b64encode(content if name.endswith(".xz") else lzma.compress(content)).decode("ascii")
           for name, content in files.items()}
bootstrap = '''# Restore the exact local sources, train sources and selected ranking artifacts for offline execution.
import base64
import lzma
from pathlib import Path
import sys

_packaged_files = PAYLOAD
for _name, _content in _packaged_files.items():
    _path = Path(_name)
    _path.parent.mkdir(parents=True, exist_ok=True)
    _data = base64.b64decode(_content)
    _path.write_bytes(_data if _name.endswith(".xz") else lzma.decompress(_data))
for _name in ("data/cache/reranker/policy.json", "data/cache/reranker/model.json"):
    if _name not in _packaged_files:
        Path(_name).unlink(missing_ok=True)
sys.path.insert(0, str(Path.cwd()))
'''.replace("PAYLOAD", repr(payload))

def cell(identifier, source):
    return {"cell_type": "code", "id": identifier, "execution_count": None,
            "metadata": {}, "outputs": [], "source": source}

# The second cell imports the package the first restored and runs the pipeline: the code is in the notebook once
# (Kaggle refuses a push over 1 MiB, and pipeline.py alone is a third of that)
cells = [cell("offline-files", bootstrap),
         cell("main", "from casmi26 import pipeline\npipeline.main()\n")]
kernelspec = {"display_name": "Python 3", "language": "python", "name": "python3"}
json.dump({"cells": cells, "metadata": {"kernelspec": kernelspec}, "nbformat": 4, "nbformat_minor": 5}, sys.stdout)
PYTHON
  cat > "${KERNEL_DIR}/kernel-metadata.json" <<JSON
{
  "id": "${KERNEL}",
  "title": "${KERNEL#*/}",
  "code_file": "main.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": false,
  "dataset_sources": ["${RDKIT_WHEELS}", "${PUBCHEM}", "${FPNET_MODEL}", "${FPNET_POOL}", "${POOL_RANKER}",
                      "${ANALOG_LIBRARY}", "${FPNET_FULL}", "${SPEC2MOL}", "${ICEBERG}", "${GLACIER}",
                      "${NP_PRIOR}", "${ISOMER_RANKER}", "${NP_KNOWLEDGE}", "${EXTLIB}", "${EXTLIB_CONFLICTS}",
                      "${V4B_MODELS}"],
  "docker_image": "${DOCKER_IMAGE}",
  "docker_image_pinning_type": "original",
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
# A status check Kaggle does not answer (a DNS failure stopped a submission
# on 2026-10-30) is retried, up to STATUS_FAILURES in a row.
# Returns:
#   0 if the run completed, 1 if it failed or was cancelled, or if Kaggle
#   gave no status STATUS_FAILURES times in a row.
#######################################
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
  local listing version
  if [[ "${1:-}" == "--stage-only" && "$#" == 1 ]]; then
    stage_kernel
    log "Staged offline notebook in ${KERNEL_DIR}."
    return 0
  fi
  if (( $# )); then
    log "Usage: bash scripts/kaggle/submit.sh [--stage-only]" >&2
    return 2
  fi
  listing="$(remote_files)"
  if ! is_up_to_date "${listing}"; then
    download
    log "Stopping before the push: check pipeline.py on the new data, then rerun."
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
    --file submission.csv --message "${MESSAGE:-$(git -C "${REPO_ROOT}" log -1 --format='%h %s' -- casmi26/pipeline.py)}"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  main "$@"
fi
