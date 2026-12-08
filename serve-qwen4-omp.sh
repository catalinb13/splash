#!/bin/bash
# Qwen4-35B-A3B on Splash with the omp harness LoRA adapter applied at run time
# (`--lora`, incoai/splash#786): the PEFT adapter of
# harness-hub/Qwen4-35B-A3B-omp-adapted-xhigh-preview, trained with GRPO under
# Oh My Pi at reasoning effort xhigh. The adapter updates W x + (alpha/r) B (A x)
# on the 10 full-attention layers' q/k/v/o with W as quantized and A, B in BF16;
# it is not merged into the GGUF (a Q8_0 weight cannot carry a 0.3-LSB update:
# measured, the merged delta keeps a cosine of 0.09).
#
# A variant of serve-qwen4-tailscale.sh, which stays as it is: this one serves
# the adapted model alone, as the adapter wants the training sampling
# (temperature 1.0, thinking on at xhigh, no answer-side cooling), and on its
# own port so both can be compared. The adapter changes the model root, hence
# the SSD cache namespace: the first start is cold.
#
# Reach (SPLASH_BIND):
#   local   (default) bind 127.0.0.1, and expose that port on the tailnet with
#           `tailscale serve --bg` when Tailscale is up. No LAN listener.
#   tailnet bind the Tailscale address alone, as serve-qwen4-tailscale.sh does.
#   all     bind 0.0.0.0: loopback, tailnet and LAN alike (an API key is
#           recommended then: SPLASH_API_KEY).
# SPLASH_HOST overrides the address; SPLASH_PORT the port.
#
# The loop adapter (`SPLASH_LOOP=1`) is deliberately not combined: the adapter
# was trained on the stock 40-layer model, the loop runs layers 12-27 three
# times a token. Pass SPLASH_LOOP=1 to try the combination anyway.
#
# Sampling defaults: temperature 1.0 (the eval's), top_p 0.95, top_k 20,
# min_p 0.05; reasoning effort xhigh, the effort of training and evaluation;
# thinking capped at 64k tokens (the eval's per-call output limit).
#
# Context 262,144; KV int8; recurrent state fp32; activations bf16; 48G
# memory budget; PLE (engram, shard 2, Q8_0) row cache auto; prefill bounded
# per GPU command buffer; prefixes persist across restarts; cold SSD KV pages
# compress with VideoToolbox 10-bit HEVC (incoai/splash#1064).
#
# Usage: ./serve-qwen4-omp.sh [extra splash flags...]
#   SPLASH_BIND=tailnet ./serve-qwen4-omp.sh
#   SPLASH_BIND=all SPLASH_API_KEY=... ./serve-qwen4-omp.sh
#   ./serve-qwen4-omp.sh --lora /path/to/other-adapter
set -e
ROOT=/Users/pc/src/splash
PY="/Users/pc/Library/Application Support/Splash-M1/1.7.6-m1/python/bin/python3"
MODEL=/Users/pc/models/qwen4-model
DRAFT=/Users/pc/models/Qwen4-35B-A3B-Dflash2
LOOP=/Users/pc/models/Qwen4-35B-A3B-loop-t3
LORA=/Users/pc/models/Qwen4-35B-A3B-omp-adapted
TS_IP=${SPLASH_TS_IP:-100.115.210.110}
TS_HOST=${SPLASH_TS_HOST:-PCs-MacBook-Pro}
BIND=${SPLASH_BIND:-local}
PORT=${SPLASH_PORT:-8081}
LOCAL_HOST=$(scutil --get LocalHostName 2>/dev/null || hostname -s)

# The tailnet name `tailscale serve` presents (its HTTPS Host) and the address
# tailnet clients reach directly.
MAGIC=""
if tailscale status >/dev/null 2>&1; then
  MAGIC=$(tailscale status --json 2>/dev/null |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["Self"]["DNSName"].rstrip("."))' 2>/dev/null || true)
fi

case "$BIND" in
  tailnet) BIND_ADDR=${SPLASH_HOST:-$TS_IP} ;;
  all) BIND_ADDR=${SPLASH_HOST:-0.0.0.0} ;;
  local) BIND_ADDR=${SPLASH_HOST:-127.0.0.1} ;;
  *) echo "SPLASH_BIND must be local, tailnet or all, not $BIND" >&2; exit 2 ;;
esac

HOST_FLAGS=(--allowed-host localhost --allowed-host "$TS_IP" --allowed-host "$TS_HOST" --allowed-host "$LOCAL_HOST")
[ -n "$MAGIC" ] && HOST_FLAGS+=(--allowed-host "$MAGIC")

# A local bind reaches the tailnet through tailscale serve, which keeps the
# listener off the LAN. Its config outlives this script, so this also fixes one
# left pointing at another port.
if [ "$BIND" = local ] && [ -z "${SPLASH_HOST:-}" ]; then
  if tailscale status >/dev/null 2>&1; then
    if ! tailscale serve --bg "$PORT" 2>&1; then
      echo "warning: tailscale serve failed; serving 127.0.0.1:$PORT locally only" >&2
    fi
  else
    echo "note: Tailscale is down; serving 127.0.0.1:$PORT locally only." >&2
    echo "      For the tailnet too: sudo tailscale up && tailscale serve --bg $PORT" >&2
  fi
fi

LOOP_FLAGS=()
if [ "${SPLASH_LOOP:-0}" = "1" ]; then LOOP_FLAGS=(--loop-adapter "$LOOP"); fi
cd "$ROOT"
exec "$PY" -u install/launcher.py serve \
  --model unsloth/Qwen4-35B-A3B-GGUF --model-dir "$MODEL" --draft-model "$DRAFT" \
  --lora "$LORA" \
  "${LOOP_FLAGS[@]}" \
  --language-only --no-webui \
  --host "$BIND_ADDR" --port "$PORT" \
  "${HOST_FLAGS[@]}" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 48G --max-context 262144 \
  --kv-format int8 --state-format fp32 --activations bf16 \
  --persistent-cache --cache-dir /Users/pc/.splash/cache/qwen4 --max-cache-disk 20G \
  --kv-cold-codec hevc10 --kv-cold-quality 0.6 \
  --idle-release off --ple-memory auto \
  --prefill-mode bounded --prefill-bound-scope buffer \
  --default-reasoning-effort xhigh \
  --sampling-default temperature=1.0 --sampling-default top_p=0.95 \
  --sampling-default top_k=20 --sampling-default min_p=0.05 \
  --sampling-default presence_penalty=0.0 --sampling-default repetition_penalty=1.0 \
  --thinking-token-budget 65536 \
  "$@"
