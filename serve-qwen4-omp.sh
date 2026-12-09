#!/bin/bash
# Qwen4-35B-A3B on Splash with the omp harness LoRA adapter applied at run time
# (`--lora`, incoai/splash#786): wolfiesch/Qwen4-35B-A3B-omp-v3-lora (rank 16,
# alpha 32), applied at run time as W x + (alpha/r) B (A x) with W as quantized
# and A, B in BF16; it is not merged into the GGUF (a Q8_0 weight cannot carry
# a sub-LSB update). The adapter updates the full-attention layers' q/k/v/o,
# every GDN layer's in_proj_qkv/z and out_proj, and every layer's shared
# expert gate/up/down (the shared expert runs as a dense FFN beside the MoE
# passes while its segments are zeroed, model/LoraAdapter).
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
# Looping stays off: --loop-adapter is never passed. The v3 adapter was
# trained on the stock 40-layer model, and the loop runs layers 12-27 three
# times a token; the previous harness adapter is not served either.
#
# Sampling defaults: temperature 0.9 thinking with answer_temperature 0.6
# (the phase recipe, same as serve-qwen4-tailscale.sh), top_p 0.95, top_k 20,
# min_p 0.05; reasoning effort xhigh; thinking capped at 64k tokens.
#
# Context 262,144; KV int8; recurrent state fp32; activations bf16; 48G
# memory budget; PLE (engram, shard 2, Q8_0) row cache auto; prefill bounded
# per GPU command buffer; prefixes persist across restarts; cold SSD KV pages
# compress with VideoToolbox 10-bit HEVC (incoai/splash#1064).
# Perf ports landed 2026-12-09 (branch lora-on-m1loop): upstream#938/#1039/
# #1051/#928/#1048/#1031, paperniuk#144 (Apple7 MoE/GDN/sparse kernels, PLE
# mmap), #1061 suffix-draft (opt-in, off), paperniuk#142 ANE mixer (on by
# default below; measured cold-prefill 657 -> 728 tok/s at 69K tokens).
# decode-profile ABBA vs the pre-port build: prefill -3.4%, decode cycle
# -4.6% (clean pair), acceptance 4.25 vs 4.00 tok/cycle. Kernel-selection
# changes reset the SSD cache namespace once (first start cold).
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
LORA=/Users/pc/models/Qwen4-35B-A3B-omp-v3-lora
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

# ANE mixer prefill offload (paperniuk#142): +10.8% cold-prefill throughput
# measured on this M1 Max (657 -> 728 tok/s at 69K tokens). Tuning
# 2026-12-09: split (V/Q + gates) beats gates-only (713 vs 697 tok/s);
# larger prefill bound / min-rows no better. Garbled tool calls in a long
# session were long-context degradation (baseline reproduces), not the mixer.
# SPLASH_ANE_MIXER=0 turns it off.
# LoRA x multi-lane defect (2026-12-09): batched decode steps corrupt
# lanes >= 1 when a LoRA adapter is loaded (lora_tile application;
# reproduces on the pre-port baseline, draft/mixer/KV exonerated).
# Cap concurrent requests to 1 (single-lane steps are bit-clean);
# SPLASH_MAX_CONCURRENT overrides at your own risk.
export SPLASH_ANE_MIXER="${SPLASH_ANE_MIXER:-1}"
cd "$ROOT"
exec "$PY" -u install/launcher.py serve \
  --model unsloth/Qwen4-35B-A3B-GGUF --model-dir "$MODEL" --draft-model "$DRAFT" \
  --lora "$LORA" \
    --language-only --no-webui \
  --host "$BIND_ADDR" --port "$PORT" \
  "${HOST_FLAGS[@]}" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 48G --max-context 262144 \
  --max-concurrent-requests "${SPLASH_MAX_CONCURRENT:-1}" \
  --kv-format int8 --state-format fp32 --activations bf16 \
  --persistent-cache --cache-dir /Users/pc/.splash/cache/qwen4 --max-cache-disk 20G \
  --kv-cold-codec hevc10 --kv-cold-quality 0.6 \
  --idle-release off --ple-memory auto \
  --prefill-mode bounded --prefill-bound-scope buffer \
  --default-reasoning-effort xhigh \
  --sampling-default temperature=0.9 --sampling-default answer_temperature=0.6 --sampling-default top_p=0.95 \
  --sampling-default top_k=20 --sampling-default min_p=0.05 \
  --sampling-default presence_penalty=0.0 --sampling-default repetition_penalty=1.0 \
  --thinking-token-budget 65536 \
  "$@"
