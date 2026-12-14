#!/bin/bash

set -e

echo "======================================="
echo "Starting GDD Edge Services"
echo "======================================="

mkdir -p /workspace/gdd/buffer/raw
mkdir -p /workspace/gdd/buffer/predicted
mkdir -p /workspace/gdd/logs

cd /workspace/gdd/app

python3 edge_api.py > /workspace/gdd/logs/edge_api.log 2>&1 &

python3 deepstream_worker.py > /workspace/gdd/logs/edge_worker.log 2>&1

