#!/bin/bash
# Qwen4-35B-A3B on Splash 1.7.6-m1 (source build ~/src/splash, branch m1-loop),
# with Jason Titus's loop adapter OFF by default, exposed on the Tailscale tailnet.
#
# Loop: incoai/splash#979, mlx/default_t3 (24.5 MB, layers 12-27 three times a
# token). Set SPLASH_LOOP=1 to serve the looped model instead.
# Also includes paperniuk/splash#125 (Q4_K/IQ4_XS/Q6_K MoE column tile).
#
# Sampling defaults are the authors' thinking mode with min_p raised to 0.05.
# Context 262,144; KV bf16; prefixes persist across restarts; the engram
# (shard 2, Q8_0) gets a 1023 MiB row cache.
#
# Measured on this M1 Max (authors' sampling, 256K, bf16 KV):
#   no loop   63.0 tok/s  (default)
#   loop T=3  36.6 tok/s  (0.58x of no-loop, matching #979; SPLASH_LOOP=1)
#
# Network: binds the Tailscale address alone; tailscale must be up first.
#   sudo tailscale up
# SPLASH_HOST / SPLASH_PORT / SPLASH_API_KEY override bind, port and key.
#
# Usage: ./serve-qwen4-tailscale.sh [extra splash flags...]
set -e
ROOT=/Users/pc/src/splash
PY="/Users/pc/Library/Application Support/Splash-M1/1.7.6-m1/python/bin/python3"
MODEL=/Users/pc/models/qwen4-model
DRAFT=/Users/pc/models/Qwen4-35B-A3B-Dflash2
LOOP=/Users/pc/models/Qwen4-35B-A3B-loop-t3
TS_IP=${SPLASH_TS_IP:-100.115.210.110}
TS_HOST=${SPLASH_TS_HOST:-PCs-MacBook-Pro}
LOOP_FLAGS=()
if [ "${SPLASH_LOOP:-0}" = "1" ]; then LOOP_FLAGS=(--loop-adapter "$LOOP"); fi
cd "$ROOT"
exec "$PY" -u install/launcher.py serve \
  --model unsloth/Qwen4-35B-A3B-GGUF --model-dir "$MODEL" --draft-model "$DRAFT" \
  "${LOOP_FLAGS[@]}" \
  --language-only --no-webui \
  --host "${SPLASH_HOST:-$TS_IP}" --port "${SPLASH_PORT:-8080}" \
  --allowed-host "$TS_IP" --allowed-host "$TS_HOST" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 56G --max-context 262144 \
  --kv-format bf16 --activations bf16 \
  --persistent-cache --cache-dir /Users/pc/.splash/cache/qwen4 --max-cache-disk 20G \
  --idle-release off --ple-memory 1G \
  --sampling-default temperature=1.0 --sampling-default top_p=0.95 \
  --sampling-default top_k=20 --sampling-default min_p=0.05 \
  --sampling-default presence_penalty=0.0 --sampling-default repetition_penalty=1.0 \
  --thinking-token-budget 262144 \
  "$@"