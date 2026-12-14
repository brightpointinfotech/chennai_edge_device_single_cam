#!/bin/bash

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
INCLUDE_DIR="/opt/nvidia/deepstream/deepstream/sources/includes"
CUDA_INCLUDE_DIR="${CUDA_INCLUDE_DIR:-/usr/local/cuda/include}"
OUTPUT="$PROJECT_ROOT/app/libnvdsinfer_custom_impl_yolo26.so"

if [ ! -f "$CUDA_INCLUDE_DIR/cuda_runtime_api.h" ]; then
    CUDA_INCLUDE_DIR="$(find /usr/local -path '*/include/cuda_runtime_api.h' -print -quit 2>/dev/null || true)"
    CUDA_INCLUDE_DIR="${CUDA_INCLUDE_DIR%/cuda_runtime_api.h}"
fi

if [ ! -f "$CUDA_INCLUDE_DIR/cuda_runtime_api.h" ]; then
    echo "CUDA header not found. Set CUDA_INCLUDE_DIR to the directory containing cuda_runtime_api.h." >&2
    exit 1
fi

mkdir -p "$(dirname "$OUTPUT")"

g++ -std=c++14 -shared -fPIC \
    -I"$INCLUDE_DIR" \
    -I"$CUDA_INCLUDE_DIR" \
    "$PROJECT_ROOT/app/deepstream_yolo26_parser.cpp" \
    -o "$OUTPUT"

echo "Built $OUTPUT"