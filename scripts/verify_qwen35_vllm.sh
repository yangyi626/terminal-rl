#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${SWEGYM_GRPO_MODEL_PATH:-${REPO_ROOT}/../LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success}"
VLLM_PYTHON="${SWEGYM_VLLM_PYTHON:-${REPO_ROOT}/.venv-qwen35-vllm/bin/python}"
PORT="${SWEGYM_VLLM_PORT:-9011}"
HOST="${SWEGYM_VLLM_HOST:-127.0.0.1}"
MODEL_NAME="${SWEGYM_GRPO_MODEL_NAME:-swegym-openhands-sft}"
LOG_DIR="${SWEGYM_VLLM_VERIFY_LOG_DIR:-${REPO_ROOT}/logs/qwen35_vllm_verify/$(date +%Y%m%d_%H%M%S)}"
CUDA_VISIBLE_DEVICES_VALUE="${SWEGYM_VLLM_CUDA_VISIBLE_DEVICES:-0}"
TIMEOUT_S="${SWEGYM_VLLM_STARTUP_TIMEOUT:-900}"
MAX_MODEL_LEN="${SWEGYM_VLLM_MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${SWEGYM_VLLM_GPU_MEMORY_UTILIZATION:-0.45}"
DTYPE="${SWEGYM_VLLM_DTYPE:-bfloat16}"
ENABLE_LORA="${SWEGYM_VLLM_ENABLE_LORA:-1}"
ENFORCE_EAGER="${SWEGYM_VLLM_ENFORCE_EAGER:-1}"
EXTRA_ARGS="${SWEGYM_VLLM_EXTRA_ARGS:-}"

SERVER_PID=""

log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

cleanup() {
  local exit_code=$?
  set +e
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    sleep 2
  fi
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill -9 "${SERVER_PID}" 2>/dev/null || true
  fi
  log "logs: ${LOG_DIR}"
  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

wait_http() {
  local url="$1"
  local name="$2"
  local start
  start="$(date +%s)"
  while true; do
    if curl -fsS "${url}" >/dev/null 2>&1; then
      return 0
    fi
    if (( "$(date +%s)" - start > TIMEOUT_S )); then
      echo "Timed out waiting for ${name}: ${url}" >&2
      tail -n 160 "${LOG_DIR}/vllm.log" >&2 || true
      return 1
    fi
    if [[ -n "${SERVER_PID}" ]] && ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "${name} exited before becoming healthy" >&2
      tail -n 200 "${LOG_DIR}/vllm.log" >&2 || true
      return 1
    fi
    sleep 2
  done
}

if [[ ! -x "${VLLM_PYTHON}" ]]; then
  echo "Missing vLLM python: ${VLLM_PYTHON}" >&2
  echo "Run scripts/setup_qwen35_vllm_env.sh first, or set SWEGYM_VLLM_PYTHON." >&2
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Missing model path: ${MODEL_PATH}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}"

log "model: ${MODEL_PATH}"
log "python: ${VLLM_PYTHON}"
log "port: ${PORT}"
log "cuda: ${CUDA_VISIBLE_DEVICES_VALUE}"

"${VLLM_PYTHON}" - <<'PY' | tee "${LOG_DIR}/versions.txt"
import importlib.metadata as md
for package in ["vllm", "transformers", "torch", "peft"]:
    try:
        print(f"{package}={md.version(package)}")
    except md.PackageNotFoundError:
        print(f"{package}=missing")
PY

args=(
  -m vllm.entrypoints.openai.api_server
  --host "${HOST}"
  --port "${PORT}"
  --model "${MODEL_PATH}"
  --served-model-name "${MODEL_NAME}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --max-model-len "${MAX_MODEL_LEN}"
  --dtype "${DTYPE}"
  --trust-remote-code
)

if [[ "${ENABLE_LORA}" == "1" ]]; then
  args+=(--enable-lora --max-lora-rank "${SWEGYM_VLLM_MAX_LORA_RANK:-16}")
fi

if [[ "${ENFORCE_EAGER}" == "1" ]]; then
  args+=(--enforce-eager)
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
  # shellcheck disable=SC2206
  extra_args_array=(${EXTRA_ARGS})
  args+=("${extra_args_array[@]}")
fi

log "starting vLLM"
(
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES_VALUE}"
  export VLLM_USE_V1="${VLLM_USE_V1:-0}"
  "${VLLM_PYTHON}" "${args[@]}"
) >"${LOG_DIR}/vllm.log" 2>&1 &
SERVER_PID=$!

wait_http "http://${HOST}:${PORT}/health" "vLLM"

log "checking /v1/models"
curl -fsS "http://${HOST}:${PORT}/v1/models" | tee "${LOG_DIR}/models.json" >/dev/null

log "checking chat completions with logprobs"
"${VLLM_PYTHON}" - <<PY | tee "${LOG_DIR}/chat_logprobs_check.json"
import json
import requests

url = "http://${HOST}:${PORT}/v1/chat/completions"
payload = {
    "model": "${MODEL_NAME}",
    "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
    "temperature": 0,
    "max_tokens": 8,
    "logprobs": True,
    "top_logprobs": 1,
}
resp = requests.post(url, json=payload, timeout=120)
print(json.dumps({"status_code": resp.status_code, "body": resp.json()}, ensure_ascii=False, indent=2))
resp.raise_for_status()
body = resp.json()
choice = body["choices"][0]
logprobs = choice.get("logprobs") or choice.get("message", {}).get("logprobs")
if not logprobs:
    raise SystemExit("missing logprobs in chat completion response")
PY

log "checking LoRA endpoint presence"
"${VLLM_PYTHON}" - <<PY | tee "${LOG_DIR}/lora_endpoint_check.json"
import json
import requests

url = "http://${HOST}:${PORT}/v1/load_lora_adapter"
payload = {"lora_name": "endpoint_probe", "lora_path": "/path/that/does/not/exist"}
resp = requests.post(url, json=payload, timeout=30)
print(json.dumps({"status_code": resp.status_code, "text": resp.text[:1000]}, ensure_ascii=False, indent=2))
if resp.status_code == 404:
    raise SystemExit("vLLM LoRA endpoint is missing")
PY

log "vLLM verification passed"
