#!/bin/bash
# Qwen4-35B-A3B on Splash 1.7.6-m1 (source build ~/src/splash, branch m1-loop),
# with Jason Titus's loop adapter OFF by default, exposed on the Tailscale tailnet.
# wolfiesch/Qwen4-35B-A3B-omp-v3-lora is ON by default (--lora): attention
# q/k/v/o, GDN in_proj_qkv/z + out_proj, and the shared expert.
#
# Loop: incoai/splash#979, Looped-Qwen4-35B-A3B v2.2 mlx/default_t3 (24.5 MB,
# layers 12-27 three times a token; zero-LoRA bridges whose gates open to
# 24.7%, vs 1.9% under the retracted v1 layer-LoRA recipe). SPLASH_LOOP=1
# serves the looped model. The pre-v2.2 export is kept in
# Qwen4-35B-A3B-loop-t3-pre-v22. Also includes paperniuk/splash#125
# (Q4_K/IQ4_XS/Q6_K MoE column tile).
#
# v2.2 controlled re-test (2026-12-07): the loop ties stock on general
# accuracy but cuts thinking tokens ~46-49% on structured planning and bug
# repair (~9% faster wall-clock, ~half the KV cache); on open-ended
# Olympiad math and competition coding it averages the same length at
# ~1.8x slower. The default stays off for this box's mixed workload.
#
# Sampling defaults: temperature 0.9 (authors' thinking mode), top_p 0.95,
# top_k 20, min_p 0.05; thinking capped at 8k tokens per request.
# Phase temperature (protocol v18, 2026-12-07): answer_temperature 0.6 — a
# thinking request samples its thinking at temperature 0.9 and, once its
# thinking ends (its close selected, or forced by the budget), its answer at
# 0.6. The "think hot, answer cool" recipe of the Qwen4-35B-A3B phase-
# temperature sweep (its peak T_think 0.93 / T_ans 0.6; 0.90 and 0.93 sat
# within noise of each other at N=198, the answer-side cooling is the
# measured gain). To try the exact peak: --sampling-default temperature=0.93
#
# Context 262,144; KV int8; recurrent state fp32; activations bf16; 48G
# memory budget; PLE (engram, shard 2, Q8_0) row cache auto; prefill bounded
# per GPU command buffer; prefixes persist across restarts. Cold SSD KV pages
# compress with VideoToolbox 10-bit HEVC (incoai/splash#1064): ~2x more
# conversation history fits the 20G quota at near-raw restore latency; live
# RAM KV stays int8. The codec does not change the cache namespace, so the
# existing raw cache is still adopted; only new cold persists compress.
#
# Measured on this M1 Max (authors' sampling, 256K, bf16 KV; v2.2 keeps the
# same 3-pass compute, so the rates carry over):
#   no loop   63.0 tok/s  (default)
#   loop T=3  36.6 tok/s  (0.58x of no-loop, matching #979; SPLASH_LOOP=1)
# Perf ports landed 2026-12-09: upstream#938/#1039/#1051/#928/#1048/#1031,
# paperniuk#144 Apple7 kernels, #1061 suffix-draft (opt-in), paperniuk#142
# ANE mixer on by default below (cold prefill 657 -> 728 tok/s at 69K).
# decode-profile ABBA vs pre-port: prefill -3.4%, decode -4.6%.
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
LORA=/Users/pc/models/Qwen4-35B-A3B-omp-v3-lora
TS_IP=${SPLASH_TS_IP:-100.115.210.110}
TS_HOST=${SPLASH_TS_HOST:-PCs-MacBook-Pro}
LOOP_FLAGS=()
if [ "${SPLASH_LOOP:-0}" = "1" ]; then LOOP_FLAGS=(--loop-adapter "$LOOP"); fi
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
  "${LOOP_FLAGS[@]}" \
  --language-only --no-webui \
  --host "${SPLASH_HOST:-$TS_IP}" --port "${SPLASH_PORT:-8080}" \
  --allowed-host "$TS_IP" --allowed-host "$TS_HOST" \
  ${SPLASH_API_KEY:+--api-key "$SPLASH_API_KEY"} \
  --max-memory 48G --max-context 262144 \
  --max-concurrent-requests "${SPLASH_MAX_CONCURRENT:-1}" \
  --kv-format int8 --state-format fp32 --activations bf16 \
  --persistent-cache --cache-dir /Users/pc/.splash/cache/qwen4 --max-cache-disk 20G \
  --kv-cold-codec hevc10 --kv-cold-quality 0.6 \
  --idle-release off --ple-memory auto \
  --prefill-mode bounded --prefill-bound-scope buffer \
  --sampling-default temperature=0.9 --sampling-default top_p=0.95 \
  --sampling-default top_k=20 --sampling-default min_p=0.05 \
  --sampling-default answer_temperature=0.6 \
  --sampling-default presence_penalty=0.0 --sampling-default repetition_penalty=1.0 \
  --thinking-token-budget 8192 \
  "$@"