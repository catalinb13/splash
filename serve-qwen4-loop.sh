#!/bin/bash
# Back-compat wrapper: looping is now the default in serve-qwen4-tailscale.sh.
exec "$(dirname "$0")/serve-qwen4-tailscale.sh" "$@"