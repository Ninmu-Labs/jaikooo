#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DURATION="${1:-21600}"
SAMPLE_INT="${2:-15}"
PORT="${3:-18099}"
TS="$(date -u +%Y%m%d-%H%M%S)"
OUT_DIR="${REPO}/benchmarks/results/soak_${TS}"

mkdir -p "${OUT_DIR}"
export PYTHONUNBUFFERED=1

echo "[run_soak] Starting jaikooo soak test at $(date -u +%Y-%m-%dT%H:%M:%SZ)" | tee -a "${OUT_DIR}/runner.log"
echo "[run_soak] duration=${DURATION}s sample_interval=${SAMPLE_INT}s port=${PORT} out=${OUT_DIR}" | tee -a "${OUT_DIR}/runner.log"

cd "${REPO}"
if command -v systemd-inhibit >/dev/null 2>&1; then
    systemd-inhibit --what=idle:sleep --who="jaikooo-soak" --why="jaikooo 6-hour overnight soak test" \
        python3 "${REPO}/tools/soak_test.py" \
            --duration "${DURATION}" \
            --sample-interval "${SAMPLE_INT}" \
            --port "${PORT}" \
            --ctx 65536 \
            --sessions 8 \
            --out-dir "${OUT_DIR}" \
            2>&1 | tee -a "${OUT_DIR}/runner.log"
else
    python3 "${REPO}/tools/soak_test.py" \
        --duration "${DURATION}" \
        --sample-interval "${SAMPLE_INT}" \
        --port "${PORT}" \
        --ctx 65536 \
        --sessions 8 \
        --out-dir "${OUT_DIR}" \
        2>&1 | tee -a "${OUT_DIR}/runner.log"
fi
