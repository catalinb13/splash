#!/bin/bash
# Qwen4-35B-A3B on localhost only (no Tailscale), loop adapter on by default.
# Same build and flags as serve-qwen4-tailscale.sh; SPLASH_LOOP=0 disables the loop.
# Port defaults to 8081 so it can run beside the tailnet instance on 8080.
exec "$(dirname "$0")/serve-qwen4-tailscale.sh" \
  --host 127.0.0.1 --port "${SPLASH_PORT:-8081}" "$@"