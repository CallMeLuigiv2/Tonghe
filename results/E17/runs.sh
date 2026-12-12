#!/bin/bash
# E17: llama.cpp's own expert cache on the first PC (Ryzen 9 5900X, 32 GB RAM, RTX 4070 12 GB,
# PCIe 4, NVMe SSD; Windows, HAGS on). llama.cpp b13171 (commit 88405c1af), official Windows
# CUDA 12.4 build (zip digests checked against the release). Model: the Qwen4-35B-A3B
# abliterated "mix-31g" GGUF (30.9 GB, read in place). Status bar stopped during the runs.
# Run from the Tonghe root.
#
#   STEP=tune    LLAMA=... MODEL=... TUNE=...                    bash results/E17/runs.sh
#   STEP=runs    LLAMA=... MODEL=... LOGS=... MIB=7552 SHARE=0     (the five settings)
#   STEP=det     LLAMA=... MODEL=... LOGS=...                      (same output? 3 repeats a start)
#   STEP=det2    LLAMA=... MODEL=... LOGS=...                      (MTP-3 variants, 5 repeats)
#   STEP=ollama  (the owner's current setup, loads the model in Ollama; MODEL not used)
#   STEP=ub      LLAMA=... MODEL=... LOGS=...                      (prompt batch 2048)
#   STEP=diag    LLAMA=... MODEL=... LOGS=...                      (full GPU or not; read the
#                shared GPU memory of llama-server meanwhile from Windows' GPU Process Memory counters)
# Order on 2026-12-12: tune, runs, det, det2, ollama, ub, diag.
#
# Paths on the PC stay out of the results: LLAMA = the build folder, MODEL = the GGUF,
# LOGS and TUNE = folders outside the repository (the logs hold local paths).
set -euo pipefail
: "${STEP:?}"
if [ "$STEP" = ollama ]; then
  cd tools
  for i in 1 2; do python e17_ollama.py --model orcarouter/Qwen4-35B-A3B-abliterated:mix-31g --label ollama-$i --out ../results/E17/ollama.jsonl --code ../../jiansu/bench/e15c_diag.cpp; done
  exit 0
fi
: "${LLAMA:?}" "${MODEL:?}"
SERVER="$LLAMA/llama-server.exe"
COMMON="-c 16384 -np 1"
CODE=../jiansu/bench/e15c_diag.cpp   # Jiansu at bac3a53: the long prompt is its first 14,000 characters

if [ "$STEP" = tune ]; then
  # llama.cpp's tuner (scripts/moe-cache-tune.py at b13171) on all experts in host memory:
  # 6 server starts (2 cache sizes x CPU shares 0, 0.5, 0.95), then a replay of the routing
  # for other sizes and shares; prints the recommended settings. Its errors go to stderr.
  : "${TUNE:?}"
  python "$LLAMA/moe-cache-tune.py" --out "$TUNE" -- "$SERVER" -m "$MODEL" -cmoe $COMMON > results/E17/tune.txt
  exit 0
fi

TUNED_ARGS="-cmoe $COMMON --moe-cache-mib 7552 --moe-cache-cpu-share 0"
MTP3="--spec-type draft-mtp --spec-draft-n-max 3"
if [ "$STEP" = det ] || [ "$STEP" = det2 ]; then
  : "${LOGS:?}"
  D="python tools/e17_det.py --exe $SERVER --model $MODEL --out results/E17/det.jsonl --logs $LOGS"
  if [ "$STEP" = det ]; then
    $D --label mtp3-a -- $TUNED_ARGS $MTP3
    $D --label fit    -- $COMMON
    $D --label tuned  -- $TUNED_ARGS
    $D --label cmoe0  -- -cmoe $COMMON
    $D --label mtp1   -- $TUNED_ARGS --spec-type draft-mtp --spec-draft-n-max 1
    $D --label mtp3-b -- $TUNED_ARGS $MTP3
  else
    $D --repeats 5 --label mtp3-nobs    -- $TUNED_ARGS $MTP3 --no-spec-draft-backend-sampling
    $D --repeats 5 --label mtp3-nocache -- -cmoe $COMMON $MTP3
    $D --repeats 5 --label mtp3-fit     -- $COMMON $MTP3
  fi
  exit 0
fi
if [ "$STEP" = ub ] || [ "$STEP" = diag ]; then
  : "${LOGS:?}"
  UB="-b 2048 -ub 2048"
  if [ "$STEP" = ub ]; then
    B="python tools/e17_bench.py --exe $SERVER --model $MODEL --out results/E17/runs-ub.jsonl --logs $LOGS --code $CODE"
    $B --label tuned-ub2048     -- $TUNED_ARGS $UB || true
    $B --label fit-ub2048       -- $COMMON $UB || true
    $B --label tuned7040-ub2048 -- -cmoe $COMMON --moe-cache-mib 7040 --moe-cache-cpu-share 0 $UB || true
  else
    B="python tools/e17_bench.py --exe $SERVER --model $MODEL --out results/E17/runs-diag.jsonl --logs $LOGS --code $CODE"
    $B --label diag-tuned-ub2048 -- $TUNED_ARGS $UB || true
    $B --label diag-tuned-ub512  -- $TUNED_ARGS || true
  fi
  exit 0
fi

# Five settings, two server starts each, in the order A B C D E E D C B A. A failed start
# writes a line with "error" and the sequence goes on (its mirror still runs).
#   fit    = llama.cpp's default placement (--fit on: as many experts on the GPU as fit, no cache)
#   cmoe0  = all experts in host memory, no cache
#   tuned  = all experts in host memory + the cache settings the tuner recommended
#            (tune.txt: --moe-cache-mib 7552 --moe-cache-cpu-share 0)
#   mtp1   = tuned + MTP drafting (the model's own draft layer), 1 draft token
#   mtp3   = tuned + MTP drafting, 3 draft tokens (llama.cpp's default --spec-draft-n-max)
: "${LOGS:?}" "${MIB:?}" "${SHARE:?}"
OUT=results/E17/runs.jsonl
run() { python tools/e17_bench.py --exe "$SERVER" --model "$MODEL" --out "$OUT" --logs "$LOGS" --code "$CODE" --label "$@" || echo "FAILED: $1"; }
TUNED="-cmoe $COMMON --moe-cache-mib $MIB --moe-cache-cpu-share $SHARE"
run fit-1   -- $COMMON
run cmoe0-1 -- -cmoe $COMMON
run tuned-1 -- $TUNED
run mtp1-1  -- $TUNED --spec-type draft-mtp --spec-draft-n-max 1
run mtp3-1  -- $TUNED --spec-type draft-mtp --spec-draft-n-max 3
run mtp3-2  -- $TUNED --spec-type draft-mtp --spec-draft-n-max 3
run mtp1-2  -- $TUNED --spec-type draft-mtp --spec-draft-n-max 1
run tuned-2 -- $TUNED
run cmoe0-2 -- -cmoe $COMMON
run fit-2   -- $COMMON
