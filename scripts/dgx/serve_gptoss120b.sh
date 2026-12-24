#!/usr/bin/env bash
# ==============================================================================
# vLLM Launch Script: openai/gpt-oss-120b
# ==============================================================================
# Launch (background, persistent):
#   mkdir -p Mehul/logs
#   nohup bash Mehul/scripts/dgx/serve_gptoss120b.sh > Mehul/logs/vllm_gptoss120b.log 2>&1 &
#
# Health check:
#   curl http://localhost:8001/v1/models
#
# Notes:
#   - Strictly runs inside Mehul/.venv with HF/vLLM caches in Mehul/.cache/.
#   - Native MXFP4 quantization (auto-detected by vLLM; do not override --quantization).
#   - Text-only defaults (no audio/video/image encoders).
#   - Concise generation / low reasoning overhead: pass reasoning_effort="low"
#     (or system instruction "Reasoning: low") and temperature=0.0 from the client
#     so GraphRAG extraction avoids verbose chain-of-thought tokens.
#   - Override port or VRAM fraction via VLLM_PORT (default 8001) and
#     VLLM_GPU_MEM_UTIL (default 0.82), e.g.:
#       VLLM_PORT=8002 VLLM_GPU_MEM_UTIL=0.80 nohup bash Mehul/scripts/dgx/serve_gptoss120b.sh > Mehul/logs/vllm_gptoss120b.log 2>&1 &
# ==============================================================================

set -euo pipefail

MODEL_ID="openai/gpt-oss-120b"
HOST="127.0.0.1"
PORT="${VLLM_PORT:-8001}"
MAX_MODEL_LEN="8192"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.82}"

# --- Resolve Mehul/ sandbox directory ---
if [[ -d "${PWD}/Mehul/.venv" ]]; then
    MEHUL_DIR="${PWD}/Mehul"
elif [[ -d "${PWD}/rehan1/Mehul/.venv" ]]; then
    MEHUL_DIR="${PWD}/rehan1/Mehul"
elif [[ "$(basename "${PWD}")" == "Mehul" && -d "${PWD}/.venv" ]]; then
    MEHUL_DIR="${PWD}"
else
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    CANDIDATE="$(cd "${SCRIPT_DIR}/../.." && pwd)"
    if [[ -d "${CANDIDATE}/.venv" ]]; then
        MEHUL_DIR="${CANDIDATE}"
    elif [[ -d "${CANDIDATE}/../.venv" ]]; then
        MEHUL_DIR="$(cd "${CANDIDATE}/.." && pwd)"
    else
        echo "ERROR: Could not locate Mehul/.venv. Run from the parent dir containing Mehul/ or from inside Mehul/." >&2
        exit 1
    fi
fi

MEHUL_DIR="$(cd "${MEHUL_DIR}" && pwd)"
VENV_DIR="${MEHUL_DIR}/.venv"

# --- Strictly activate Mehul/.venv and confine caches inside Mehul/.cache/ ---
# shellcheck source=/dev/null
source "${VENV_DIR}/bin/activate"

PYTHON_BIN="$(command -v python)"
case "${PYTHON_BIN}" in
    "${VENV_DIR}/"*) ;;
    *)
        echo "ERROR: Active python (${PYTHON_BIN}) is NOT inside ${VENV_DIR}/" >&2
        exit 1
        ;;
esac

export HF_HOME="${MEHUL_DIR}/.cache/huggingface"
export VLLM_CACHE_ROOT="${MEHUL_DIR}/.cache/vllm"
export XDG_CACHE_HOME="${MEHUL_DIR}/.cache/xdg"
PID_FILE="${MEHUL_DIR}/logs/vllm.pid"
mkdir -p "${HF_HOME}" "${VLLM_CACHE_ROOT}" "${XDG_CACHE_HOME}" "${MEHUL_DIR}/logs"

echo "[INFO] Model: ${MODEL_ID} (native MXFP4)"
echo "[INFO] Python: ${PYTHON_BIN}"
echo "[INFO] Port: ${PORT} | GPU mem util: ${GPU_MEM_UTIL}"
echo "[INFO] HF_HOME=${HF_HOME}"
echo "[INFO] VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT}"

is_port_free() {
    "${PYTHON_BIN}" -c "
import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind(('${HOST}', int('${PORT}')))
    s.close()
    sys.exit(0)
except OSError:
    sys.exit(1)
" 2>/dev/null
}

is_mehul_vllm_pid() {
    local pid="$1"
    [[ -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]] || return 1
    kill -0 "${pid}" 2>/dev/null || return 1
    if [[ -r "/proc/${pid}/cmdline" ]]; then
        local cmdline
        cmdline="$(tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true)"
        [[ "${cmdline}" == *"${VENV_DIR}"* && "${cmdline}" == *"vllm"* ]] && return 0
    fi
    return 1
}

# --- Cleanly stop ONLY previous Mehul/.venv vLLM server processes ---
stop_existing_vllm() {
    local uid stopped_any=0
    uid="$(id -u)"

    # 1. Stop PID recorded in Mehul/logs/vllm.pid if it belongs to Mehul/.venv vLLM.
    if [[ -f "${PID_FILE}" ]]; then
        local old_pid
        old_pid="$(tr -d '[:space:]' < "${PID_FILE}" 2>/dev/null || true)"
        if is_mehul_vllm_pid "${old_pid}"; then
            echo "[INFO] Stopping previous Mehul vLLM PID ${old_pid}..."
            kill -TERM "${old_pid}" 2>/dev/null || true
            stopped_any=1
        fi
        rm -f "${PID_FILE}"
    fi

    # 2. Stop any other user-owned vLLM process running strictly from Mehul/.venv.
    if command -v pgrep >/dev/null 2>&1; then
        local pids
        pids="$(pgrep -u "${uid}" -f "${VENV_DIR}.*vllm" 2>/dev/null || true)"
        for pid in ${pids}; do
            if [[ "${pid}" != "$$" ]] && is_mehul_vllm_pid "${pid}"; then
                echo "[INFO] Stopping Mehul/.venv vLLM PID ${pid}..."
                kill -TERM "${pid}" 2>/dev/null || true
                stopped_any=1
            fi
        done
    fi

    # 3. If we stopped a Mehul vLLM process, wait up to 30s for port ${PORT} to be free.
    if [[ "${stopped_any}" -eq 1 ]]; then
        local port_free=0
        for _ in $(seq 1 30); do
            if is_port_free; then
                port_free=1
                break
            fi
            sleep 1
        done

        if [[ "${port_free}" -ne 1 ]]; then
            echo "[WARN] Sending SIGKILL to lingering Mehul/.venv vLLM processes..." >&2
            if command -v pgrep >/dev/null 2>&1; then
                local pids
                pids="$(pgrep -u "${uid}" -f "${VENV_DIR}.*vllm" 2>/dev/null || true)"
                for pid in ${pids}; do
                    if [[ "${pid}" != "$$" ]] && is_mehul_vllm_pid "${pid}"; then
                        kill -KILL "${pid}" 2>/dev/null || true
                    fi
                done
            fi
            sleep 2
        fi
    fi

    # 4. Never kill unrelated/foreign listeners on port ${PORT}.
    if ! is_port_free; then
        echo "ERROR: Port ${PORT} is already bound by a non-Mehul process. Refusing to kill it." >&2
        echo "       Re-run with a free port, e.g.: VLLM_PORT=8002 bash $0" >&2
        exit 1
    fi
    echo "[INFO] Port ${PORT} is free."
}

stop_existing_vllm

# --- Start vLLM server (record PID before exec so PID matches vllm) ---
echo $$ > "${PID_FILE}"
echo "[INFO] Starting vLLM on http://${HOST}:${PORT} (PID $$) ..."
exec vllm serve "${MODEL_ID}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --enable-prefix-caching
