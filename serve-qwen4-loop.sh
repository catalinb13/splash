#!/bin/bash
# Back-compat alias for serve-qwen4-tailscale.sh. Looping is OFF by default
# there (SPLASH_LOOP=1 enables it); the wolfie v3 LoRA is on by default.
exec "$(dirname "$0")/serve-qwen4-tailscale.sh" "$@"