#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .kalmar/cache
stage=$(mktemp -d .kalmar/prepare-XXXXXXXX)
trap 'rm -rf "$stage"' EXIT
bash notebook/cpu.sh "${stage##*/}" prepare >"$stage/kernel.tar"
tar tf "$stage/kernel.tar" >/dev/null
mv "$stage/kernel.tar" .kalmar/cache/kernel.tar
