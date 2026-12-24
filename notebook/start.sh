#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == --gpu && -z ${KALMAR_LIBS:-} ]]; then
    for dir in "$HOME"/.local/lib/python*/site-packages/nvidia/{cudnn,cu13}/lib; do
        if [[ -d "$dir" ]]; then export KALMAR_LIBS="${KALMAR_LIBS:+$KALMAR_LIBS:}$dir"; fi
    done
fi
exec target/debug/kalmar-server "$@"
