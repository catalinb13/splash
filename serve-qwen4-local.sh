#!/bin/bash
# Qwen4-35B-A3B on localhost only (no Tailscale), loop adapter off by default.
# Same build and flags as serve-qwen4-tailscale.sh (wolfie v3 LoRA on by
# default); SPLASH_LOOP=1 enables the loop.
# Port defaults to 8081 so it can run beside the tailnet instance on 8080.
exec "$(dirname "$0")/serve-qwen4-tailscale.sh" \
  --host 127.0.0.1 --port "${SPLASH_PORT:-8081}" "$@"