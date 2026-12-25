#!/usr/bin/env bash
set -euo pipefail

PROFILE="auto"
CHECK_ONLY=0
SKIP_MODEL_DOWNLOAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --profile requires an argument (auto|cpu-openvino|cuda|amd)" >&2
        exit 2
      fi
      PROFILE="$2"
      shift 2
      ;;
    --check-only)
      CHECK_ONLY=1
      shift
      ;;
    --skip-model-download)
      SKIP_MODEL_DOWNLOAD=1
      shift
      ;;
    -h|--help)
      echo "Usage: install.sh [--profile auto|cpu-openvino|cuda|amd] [--check-only] [--skip-model-download]"
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

case "${PROFILE}" in
  auto|cpu-openvino|cuda|amd) ;;
  *)
    echo "ERROR: Invalid profile '${PROFILE}'. Expected: auto, cpu-openvino, cuda, amd" >&2
    exit 2
    ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PY_BIN=""
PY_VER=""
for cand in python3 python3.12 python3.11 python3.10 python; do
  if command -v "${cand}" >/dev/null 2>&1; then
    if "${cand}" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >/dev/null 2>&1; then
      PY_BIN="$(command -v "${cand}")"
      PY_VER="$("${PY_BIN}" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')")"
      break
    fi
  fi
done

if [[ -z "${PY_BIN}" ]]; then
  echo "ERROR: Python 3.10 or newer is required." >&2
  exit 1
fi

if [[ "${PROFILE}" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    PROFILE="cuda"
  else
    PROFILE="cpu-openvino"
  fi
fi

REQ_FILE="${REPO_ROOT}/local_engine/requirements/${PROFILE}.txt"
if [[ ! -f "${REQ_FILE}" ]]; then
  echo "ERROR: Requirements profile not found: ${REQ_FILE}" >&2
  exit 1
fi

VENV_DIR="${REPO_ROOT}/.venv-visionguard"
VENV_PY="${VENV_DIR}/bin/python"
VERIFY_SCRIPT="${REPO_ROOT}/scripts/verify_cloud_models.py"
VERIFY_ARGS=("--strict")
if [[ "${SKIP_MODEL_DOWNLOAD}" -eq 0 ]]; then
  VERIFY_ARGS+=("--download-uvh26")
fi

echo "[VisionGuard Installer] Python: ${PY_VER} (${PY_BIN})"
echo "[VisionGuard Installer] Selected profile: ${PROFILE}"
echo "[VisionGuard Installer] Requirements file: ${REQ_FILE}"
if [[ "${PROFILE}" == "cuda" ]]; then
  echo "[VisionGuard Installer] Planned PyTorch pre-install: --index-url https://download.pytorch.org/whl/cu124 torch torchvision"
fi
echo "[VisionGuard Installer] Planned model verification: ${VERIFY_SCRIPT} ${VERIFY_ARGS[*]}"

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
  echo "[VisionGuard Installer] CheckOnly mode active — no packages installed or downloaded."
  exit 0
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "[1/4] Creating isolated runtime at ${VENV_DIR} ..."
  "${PY_BIN}" -m venv "${VENV_DIR}"
fi

"${VENV_PY}" -m pip install --upgrade pip

echo "[2/4] Installing isolated '${PROFILE}' runtime profile (no conflicting +cpu overwrite) ..."
if [[ "${PROFILE}" == "cuda" ]]; then
  "${VENV_PY}" -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124
fi
"${VENV_PY}" -m pip install --no-cache-dir -r "${REQ_FILE}"

echo "[3/4] Verifying required production checkpoints & SHA-256 integrity ..."
if ! "${VENV_PY}" "${VERIFY_SCRIPT}" "${VERIFY_ARGS[@]}"; then
  echo "ERROR: Required production model verification failed. Ensure network access or place verified weights in models/." >&2
  exit 1
fi

echo "[4/4] Install complete! Launch VisionGuard Local Engine with:"
echo "  \"${VENV_PY}\" -m local_engine.launcher"
