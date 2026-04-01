#!/bin/bash
set -euo pipefail

ROOT="${TENSORSCRIPTPP_SRC:-$(cd "$(dirname "$0")/../../../../../.." && pwd)}"
OUT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$ROOT/build/mip-wasm"

if ! command -v emcmake >/dev/null 2>&1; then
  echo "emcmake not found on PATH" >&2
  exit 1
fi

emcmake cmake -S "$ROOT" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DTENSORSCRIPTPP_BUILD_TESTS=OFF \
  -DTENSORSCRIPTPP_BUILD_BENCH=OFF \
  -DTENSORSCRIPTPP_BUILD_WASM=ON

cmake --build "$BUILD_DIR" --target tensorscriptpp_wasm
cp "$BUILD_DIR/tensorscriptpp.wasm" "$OUT_DIR/tensorscriptpp.wasm"
