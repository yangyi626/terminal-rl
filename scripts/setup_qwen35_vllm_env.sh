#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${SWEGYM_VLLM_VENV:-${REPO_ROOT}/.venv-qwen35-vllm}"
PYTHON_BIN="${SWEGYM_VLLM_BASE_PYTHON:-python3.12}"
VLLM_SPEC="${SWEGYM_VLLM_SPEC:-vllm}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Missing uv. Install uv first or put it on PATH." >&2
  exit 1
fi

echo "[setup] venv: ${VENV_DIR}"
echo "[setup] python: ${PYTHON_BIN}"
echo "[setup] vllm spec: ${VLLM_SPEC}"

uv venv --python "${PYTHON_BIN}" "${VENV_DIR}"

uv pip install --python "${VENV_DIR}/bin/python" --upgrade pip wheel setuptools
uv pip install --python "${VENV_DIR}/bin/python" \
  "${VLLM_SPEC}" \
  "transformers>=5.6.0" \
  "peft" \
  "accelerate" \
  "fastapi" \
  "uvicorn" \
  "requests"

"${VENV_DIR}/bin/python" - <<'PY'
import importlib.metadata as md

for package in ["vllm", "transformers", "torch", "peft"]:
    try:
        print(f"{package}={md.version(package)}")
    except md.PackageNotFoundError:
        print(f"{package}=missing")
PY

echo "[setup] done"
echo "[setup] use with: export SWEGYM_VLLM_PYTHON=${VENV_DIR}/bin/python"
