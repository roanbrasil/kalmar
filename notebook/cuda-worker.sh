#!/usr/bin/env bash
set -euo pipefail
# Binary stdin/stdout. Only mount the CUDA library directory, never the workspace.
lib=${KALMAR_CUDA_LIB:-"$HOME/.local/lib/python3.10/site-packages/nvidia/cu13/lib"}
test -d "$lib" || { echo 'Set KALMAR_CUDA_LIB to the cuBLAS 13 directory' >&2; exit 1; }
exec docker run --rm -i --pull=never --network=none --read-only --cap-drop=ALL \
    --runtime=nvidia --gpus all --mount "type=bind,src=$lib,dst=/gpu/1,readonly" \
    --entrypoint /opt/bin/kalmar-compute kalmar-rust:local "$@"
