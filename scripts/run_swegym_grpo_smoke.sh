#!/usr/bin/env bash

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"
ATROPOS_ROOT="${ATROPOS_ROOT:-${WORKSPACE_ROOT}/atropos}"
ATROPOS_VENV="${ATROPOS_VENV:-${ATROPOS_ROOT}/.venv}"
AGENT_ONE_ROOT="${AGENT_ONE_ROOT:-${WORKSPACE_ROOT}/Agent-One}"
DEFAULT_VLLM_PYTHON="${REPO_ROOT}/.venv-qwen35-sft/bin/python"
if [[ ! -x "${DEFAULT_VLLM_PYTHON}" ]]; then
  DEFAULT_VLLM_PYTHON="/j02054/miniconda3/bin/python"
fi
VLLM_PYTHON="${SWEGYM_VLLM_PYTHON:-${DEFAULT_VLLM_PYTHON}}"
TRAINER_PYTHON="${SWEGYM_TRAINER_PYTHON:-${DEFAULT_VLLM_PYTHON}}"
ROLLOUT_BACKEND="${SWEGYM_ROLLOUT_BACKEND:-local_transformers}"

MODEL_PATH="${SWEGYM_GRPO_MODEL_PATH:-${REPO_ROOT}/../LlamaFactory/saves/qwen35-4b/merged/swegym_openhands_sft_success}"
CONFIG_PATH="${SWEGYM_GRPO_CONFIG_PATH:-${REPO_ROOT}/configs/swegym_terminal_grpo_smoke.yaml}"
RUN_NAME="${SWEGYM_GRPO_RUN_NAME:-swegym_terminal_grpo_smoke}"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${SWEGYM_GRPO_LOG_ROOT:-${REPO_ROOT}/logs/${RUN_NAME}}/${RUN_ID}"
ATROPOS_PORT="${SWEGYM_ATROPOS_PORT:-8000}"
VLLM_PORT="${SWEGYM_VLLM_PORT:-9001}"
API_URL="http://127.0.0.1:${ATROPOS_PORT}"
VLLM_URL="http://127.0.0.1:${VLLM_PORT}"

API_PID=""
VLLM_PID=""
ENV_PID=""
TRAINER_PID=""

mkdir -p "${RUN_DIR}" "${REPO_ROOT}/trained_model_checkpoints/${RUN_NAME}"

log() {
  printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

tail_log() {
  local file="$1"
  local lines="${2:-120}"
  if [[ -f "${file}" ]]; then
    log "tail ${file}"
    tail -n "${lines}" "${file}" >&2 || true
  fi
}

cleanup() {
  local exit_code=$?
  set +e
  for pid in "${ENV_PID}" "${TRAINER_PID}" "${VLLM_PID}" "${API_PID}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
    fi
  done
  sleep 1
  for pid in "${ENV_PID}" "${TRAINER_PID}" "${VLLM_PID}" "${API_PID}"; do
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
  done
  log "logs: ${RUN_DIR}"
  exit "${exit_code}"
}

trap cleanup EXIT INT TERM

wait_http() {
  local url="$1"
  local name="$2"
  local timeout_s="${3:-180}"
  local start
  start="$(date +%s)"
  while true; do
    if curl -fsS "${url}" >/dev/null 2>&1; then
      return 0
    fi
    if (( "$(date +%s)" - start > timeout_s )); then
      echo "Timed out waiting for ${name}: ${url}" >&2
      return 1
    fi
    sleep 1
  done
}

wait_log_pattern() {
  local file="$1"
  local pattern="$2"
  local name="$3"
  local timeout_s="${4:-300}"
  local start
  start="$(date +%s)"
  while true; do
    if [[ -f "${file}" ]] && grep -q "${pattern}" "${file}"; then
      return 0
    fi
    if (( "$(date +%s)" - start > timeout_s )); then
      echo "Timed out waiting for ${name}; pattern: ${pattern}" >&2
      tail -n 80 "${file}" >&2 || true
      return 1
    fi
    sleep 1
  done
}

require_alive() {
  local pid="$1"
  local name="$2"
  local log_file="${3:-}"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    echo "${name} process is not alive" >&2
    if [[ -n "${log_file}" ]]; then
      tail_log "${log_file}" 160
    fi
    return 1
  fi
}

wait_for_trainer() {
  local status
  local interval="${SWEGYM_MONITOR_INTERVAL:-10}"
  while kill -0 "${TRAINER_PID}" 2>/dev/null; do
    require_alive "${API_PID}" "Atropos API" "${RUN_DIR}/atropos_api.log" || return 20
    require_alive "${VLLM_PID}" "rollout server" "${RUN_DIR}/rollout_server.log" || return 21
    require_alive "${ENV_PID}" "SWE-Gym env" "${RUN_DIR}/env.log" || return 22
    sleep "${interval}"
  done

  wait "${TRAINER_PID}"
  status=$?
  return "${status}"
}

if [[ ! -x "${ATROPOS_VENV}/bin/python" ]]; then
  echo "Missing Atropos venv: ${ATROPOS_VENV}" >&2
  exit 1
fi

if [[ ! -x "${VLLM_PYTHON}" ]]; then
  echo "Missing vLLM Python: ${VLLM_PYTHON}" >&2
  echo "Set SWEGYM_VLLM_PYTHON=/path/to/python with vllm installed." >&2
  exit 1
fi

if [[ ! -x "${TRAINER_PYTHON}" ]]; then
  echo "Missing trainer Python: ${TRAINER_PYTHON}" >&2
  echo "Set SWEGYM_TRAINER_PYTHON=/path/to/python with torch and transformers installed." >&2
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Missing model path: ${MODEL_PATH}" >&2
  exit 1
fi

log "run dir: ${RUN_DIR}"
log "model: ${MODEL_PATH}"
log "config: ${CONFIG_PATH}"
log "atropos python: ${ATROPOS_VENV}/bin/python"
log "rollout backend: ${ROLLOUT_BACKEND}"
log "rollout python: ${VLLM_PYTHON}"
log "trainer python: ${TRAINER_PYTHON}"
log "rollout cuda: ${SWEGYM_VLLM_CUDA_VISIBLE_DEVICES:-0}"
log "trainer cuda: ${SWEGYM_TRAIN_CUDA_VISIBLE_DEVICES:-1}"

log "validating task manifest"
PYTHONPATH="${REPO_ROOT}" python "${REPO_ROOT}/scripts/validate_swegym_exec_tasks.py" \
  --dataset "${SWEGYM_GRPO_DATASET:-${REPO_ROOT}/examples/swegym_exec_tasks.example.jsonl}" \
  --check-repos \
  --check-verifier >"${RUN_DIR}/manifest_validation.json"

log "starting Atropos API on ${API_URL}"
(
  export PYTHONUNBUFFERED=1
  "${ATROPOS_VENV}/bin/run-api" --host 127.0.0.1 --port "${ATROPOS_PORT}"
) >"${RUN_DIR}/atropos_api.log" 2>&1 &
API_PID=$!
log "Atropos API pid: ${API_PID}"
wait_http "${API_URL}/info" "Atropos API" 120

log "starting rollout server on ${VLLM_URL}"
if [[ "${ROLLOUT_BACKEND}" == "vllm" ]]; then
  (
    export PYTHONUNBUFFERED=1
    export VLLM_USE_V1="${VLLM_USE_V1:-0}"
    export CUDA_VISIBLE_DEVICES="${SWEGYM_VLLM_CUDA_VISIBLE_DEVICES:-0}"
    "${VLLM_PYTHON}" -m vllm.entrypoints.openai.api_server \
      --host 127.0.0.1 \
      --port "${VLLM_PORT}" \
      --model "${MODEL_PATH}" \
      --served-model-name "${SWEGYM_GRPO_MODEL_NAME:-swegym-openhands-sft}" \
      --gpu-memory-utilization "${SWEGYM_VLLM_GPU_MEMORY_UTILIZATION:-0.45}" \
      --max-model-len "${SWEGYM_VLLM_MAX_MODEL_LEN:-16384}" \
      --dtype "${SWEGYM_VLLM_DTYPE:-bfloat16}" \
      --trust-remote-code \
      --enforce-eager
  ) >"${RUN_DIR}/rollout_server.log" 2>&1 &
else
  if [[ ! -f "${AGENT_ONE_ROOT}/local_model_server.py" ]]; then
    echo "Missing local_model_server.py under ${AGENT_ONE_ROOT}" >&2
    exit 1
  fi
  (
    export PYTHONUNBUFFERED=1
    export CUDA_VISIBLE_DEVICES="${SWEGYM_VLLM_CUDA_VISIBLE_DEVICES:-0}"
    export AGENT_ONE_LOCAL_MODEL_PATH="${MODEL_PATH}"
    export AGENT_ONE_LOCAL_MODEL_NAME="${SWEGYM_GRPO_MODEL_NAME:-swegym-openhands-sft}"
    export AGENT_ONE_LOCAL_MODEL_HOST="127.0.0.1"
    export AGENT_ONE_LOCAL_MODEL_PORT="${VLLM_PORT}"
    export AGENT_ONE_LOCAL_MODEL_MAX_TOKENS="${SWEGYM_LOCAL_MODEL_MAX_TOKENS:-1024}"
    "${VLLM_PYTHON}" "${AGENT_ONE_ROOT}/local_model_server.py"
  ) >"${RUN_DIR}/rollout_server.log" 2>&1 &
fi
VLLM_PID=$!
log "rollout server pid: ${VLLM_PID}"
wait_http "${VLLM_URL}/health" "rollout server" "${SWEGYM_VLLM_STARTUP_TIMEOUT:-600}"

log "starting SWE-Gym Atropos env"
(
  export PYTHONUNBUFFERED=1
  export PYTHONPATH="${REPO_ROOT}:${ATROPOS_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  "${ATROPOS_VENV}/bin/python" -m terminal_rl.swegym_grpo.env serve \
    --config "${CONFIG_PATH}" \
    --env.dataset "${SWEGYM_GRPO_DATASET:-${REPO_ROOT}/examples/swegym_exec_tasks.example.jsonl}" \
    --env.task_id "${SWEGYM_ENV_TASK_ID:-}" \
    --env.group_size "${SWEGYM_ENV_GROUP_SIZE:-1}" \
    --env.batch_size "${SWEGYM_ENV_BATCH_SIZE:-1}" \
    --env.rollout_server_url "${API_URL}" \
    --env.tokenizer_name "${MODEL_PATH}" \
    --env.total_steps "${SWEGYM_ENV_TOTAL_STEPS:-${SWEGYM_TRAINING_STEPS:-1}}" \
    --env.ensure_scores_are_not_same "${SWEGYM_ENSURE_SCORES_ARE_NOT_SAME:-false}" \
    --env.max_turns "${SWEGYM_ENV_MAX_TURNS:-3}" \
    --env.max_generation_tokens "${SWEGYM_ENV_MAX_GENERATION_TOKENS:-${SWEGYM_LOCAL_MODEL_MAX_TOKENS:-256}}" \
    --env.temperature "${SWEGYM_ENV_TEMPERATURE:-0.7}" \
    --env.top_p "${SWEGYM_ENV_TOP_P:-0.95}" \
    --env.reward_no_edit_penalty "${SWEGYM_REWARD_NO_EDIT_PENALTY:-0.05}" \
    --env.reward_edit_bonus "${SWEGYM_REWARD_EDIT_BONUS:-0.05}" \
    --env.save_trajectories_path "${RUN_DIR}/trajectories.jsonl" \
    --openai.base_url "${VLLM_URL}/v1" \
    --openai.model_name "${SWEGYM_GRPO_MODEL_NAME:-swegym-openhands-sft}" \
    --openai.tokenizer_name "${MODEL_PATH}" \
    --openai.api_key local \
    --openai.server_type "${SWEGYM_OPENAI_SERVER_TYPE:-vllm}"
) >"${RUN_DIR}/env.log" 2>&1 &
ENV_PID=$!
log "SWE-Gym env pid: ${ENV_PID}"
wait_log_pattern "${RUN_DIR}/atropos_api.log" "POST /register" "env registration" 300

log "starting trainer"
(
  cd "${ATROPOS_ROOT}"
  export PYTHONUNBUFFERED=1
  export PYTHONPATH="${ATROPOS_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  export CUDA_VISIBLE_DEVICES="${SWEGYM_TRAIN_CUDA_VISIBLE_DEVICES:-1}"
  "${TRAINER_PYTHON}" -m example_trainer.grpo \
    --model "${MODEL_PATH}" \
    --weight-bridge-mode "${SWEGYM_WEIGHT_BRIDGE_MODE:-lora_only}" \
    --atropos-url "${API_URL}" \
    --batch-size "${SWEGYM_TRAIN_BATCH_SIZE:-1}" \
    --gradient-accumulation-steps "${SWEGYM_GRAD_ACCUM:-1}" \
    --training-steps "${SWEGYM_TRAINING_STEPS:-1}" \
    --seq-len "${SWEGYM_TRAIN_SEQ_LEN:-8192}" \
    --device "${SWEGYM_TRAIN_DEVICE:-cuda}" \
    --save-path "${SWEGYM_SAVE_PATH:-${REPO_ROOT}/trained_model_checkpoints/${RUN_NAME}}" \
    --checkpoint-interval "${SWEGYM_CHECKPOINT_INTERVAL:-0}" \
    --lr "${SWEGYM_LR:-5e-7}" \
    --optimizer "${SWEGYM_OPTIMIZER:-adamw}" \
    --lora-r "${SWEGYM_LORA_R:-8}" \
    --lora-alpha "${SWEGYM_LORA_ALPHA:-16}" \
    --warmup-steps "${SWEGYM_WARMUP_STEPS:-0}" \
    --vllm-port "${SWEGYM_TRAIN_VLLM_PORT:-${VLLM_PORT}}" \
    --gpu-memory-utilization "${SWEGYM_TRAIN_VLLM_GPU_MEMORY_UTILIZATION:-0.35}" \
    --max-model-len "${SWEGYM_TRAIN_VLLM_MAX_MODEL_LEN:-8192}" \
    --skip-vllm-server
) >"${RUN_DIR}/trainer.log" 2>&1 &
TRAINER_PID=$!
log "trainer pid: ${TRAINER_PID}"

log "waiting for trainer"
if wait_for_trainer; then
  TRAINER_PID=""
  log "trainer completed"
else
  status=$?
  TRAINER_PID=""
  log "trainer failed with exit code ${status}"
  tail -n 120 "${RUN_DIR}/trainer.log" >&2 || true
  exit "${status}"
fi

log "smoke finished"
