#!/bin/bash
# Qwen4-35B-A3B on Splash 1.7.6-m1 (M1/M2 fork), tuned for this M1 Max and
# exposed on the Tailscale tailnet.
#
# Sampling defaults are the authors' (RadixArk/Qwen4-35B-A3B card, thinking mode):
#   temperature 1.0, top_p 0.95, top_k 20, min_p 0.05 (the card's 0.0 raised),
#   presence_penalty 0.0, repetition_penalty 1.0
#
# Target context 262,144; KV cache bf16 (--kv-format bf16), activations bf16.
# Prefixes persist across restarts (--persistent-cache, 20 GB of SSD) and idle
# release is off, so a restart reprocesses only what the cache never saw.
# The engram (per_layer_token_embd, Q8_0) is shard 2 of the model; --ple-memory
# 1G gives it a 1023 MiB row cache (auto takes 336 MiB), decode-neutral.
#
# Measured on this M1 Max (release 1.7.6-m1, authors' sampling, 256K, bf16 KV):
# 61.8 tok/s median; prefill 743.8 tok/s at 9.4K. (The m1-loop source build
# with #125 measures 63.0; see serve-qwen4-loop.sh.)
#
# Network: binds the Tailscale address (100.115.210.110) alone, so the server
# is not reachable from the LAN or the USB tether. Tailscale must be up first:
#   sudo tailscale up
# SPLASH_HOST overrides the bind address; SPLASH_API_KEY requires a bearer
# token; SPLASH_PORT defaults to 8080.
#
# Usage: ./serve-qwen4-tailscale.sh [extra splash flags...]
set -e
MODEL=/Users/pc/models/qwen4-model
DRAFT=/Users/pc/models/Qwen4-35B-A3B-Dflash2
TS_IP=${SPLASH_TS_IP:-100.115.210.110}
TS_HOST=${SPLASH_TS_HOST:-PCs-MacBook-Pro}
exec splash-m1 serve \
  --model unsloth/Qwen4-35B-A3B-GGUF --model-dir "$MODEL" --draft-model "$DRAFT" \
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