#!/usr/bin/env bash
# GALENOS B03 Zero-Egress Offline Partner Validation Smoke Runner (v1.0.0)
# Runs offline_wfdb_smoke_validator.py TWICE into separate ephemeral directories,
# verifies 2x byte-identical SHA-256 determinism of partner_smoke_receipt.json,
# and exits 0 ONLY if all 5 security, physics, privacy, and determinism gates PASS.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VALIDATOR="${SCRIPT_DIR}/offline_wfdb_smoke_validator.py"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export GALENOS_ZERO_EGRESS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONHASHSEED=0
export LC_ALL=C.UTF-8
export TZ=UTC

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/galenos_ecg_offline_smoke.XXXXXX")"
cleanup() {
  rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

RUN1_DIR="${TMP_ROOT}/run1"
RUN2_DIR="${TMP_ROOT}/run2"

"${PYTHON_BIN}" "${VALIDATOR}" --out-dir "${RUN1_DIR}" --seed 20261221
"${PYTHON_BIN}" "${VALIDATOR}" --out-dir "${RUN2_DIR}" --seed 20261221

RECEIPT1="${RUN1_DIR}/partner_smoke_receipt.json"
RECEIPT2="${RUN2_DIR}/partner_smoke_receipt.json"

sha256_file() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    "${PYTHON_BIN}" -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$1"
  fi
}

SHA_RUN1="$(sha256_file "${RECEIPT1}")"
SHA_RUN2="$(sha256_file "${RECEIPT2}")"

if [[ "${SHA_RUN1}" != "${SHA_RUN2}" ]] || ! cmp -s "${RECEIPT1}" "${RECEIPT2}"; then
  echo "GATE_FAIL [byte_identical_2x_determinism]: SHA_RUN1=${SHA_RUN1} != SHA_RUN2=${SHA_RUN2}" >&2
  exit 2
fi

if [[ "${1:-}" == "--write-reference-receipt" ]]; then
  cp "${RECEIPT1}" "${SCRIPT_DIR}/partner_smoke_receipt.json"
fi

if [[ -f "${SCRIPT_DIR}/partner_smoke_receipt.json" ]]; then
  SHA_REF="$(sha256_file "${SCRIPT_DIR}/partner_smoke_receipt.json")"
  if [[ "${SHA_RUN1}" != "${SHA_REF}" ]]; then
    echo "GATE_FAIL [reference_receipt_parity]: SHA_RUN1=${SHA_RUN1} != SHA_REF=${SHA_REF}" >&2
    exit 3
  fi
fi

"${PYTHON_BIN}" - "${RECEIPT1}" "${SHA_RUN1}" <<'PY'
import json
import pathlib
import sys

receipt_path = pathlib.Path(sys.argv[1])
file_sha256 = sys.argv[2]
data = json.loads(receipt_path.read_text(encoding="utf-8"))
gates = data.get("gates", {})

required_4 = [
    "zero_egress_socket_block",
    "avf_avl_auto_remap",
    "einthoven_goldberger_gate",
    "p7_small_cell_masking",
]
statuses = {}
for g in required_4:
    st = gates.get(g, {}).get("status", "MISSING")
    statuses[g] = st
    if st != "PASS":
        print(f"GATE_FAIL [{g}]: status={st}", file=sys.stderr)
        sys.exit(4)

statuses["byte_identical_2x_determinism"] = "PASS"

summary = {
    "suite": "GALENOS_B03_PARTNER_OFFLINE_SMOKE_v1.0",
    "all_5_gates_passed": True,
    "gates": statuses,
    "synthetic_records_verified": gates["p7_small_cell_masking"]["total_synthetic_records"],
    "p7_masked_flags": gates["p7_small_cell_masking"]["qc_flag_counts_p7_masked"],
    "p7_masked_partition": gates["p7_small_cell_masking"]["qc_status_partition_p7_masked"],
    "receipt_file_sha256_run1": file_sha256,
    "receipt_file_sha256_run2": file_sha256,
    "receipt_payload_sha256": data["receipt_payload_sha256"],
}
print(json.dumps(summary, indent=2, sort_keys=True))
PY
