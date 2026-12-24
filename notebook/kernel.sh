#!/bin/sh
# Seed only from trusted build inputs. Each session writes to its own tmpfs.
set -eu
export EVCXR_TMPDIR=/tmp/kalmar EVCXR_TARGET_DIR=/tmp/kalmar/target
mkdir -p "$EVCXR_TMPDIR"
if [ "${1:-}" = prepare ]; then
    printf '%s\n' ':dep kalmar-notebook = { path = "/opt/kalmar/crates/kalmar-notebook" }' \
        'use kalmar_notebook::*;' 'Tensor::ones(vec![1])' |
        evcxr --disable-readline --ide-mode >/tmp/build.log 2>&1
    grep -Fq 'Tensor { shape: [1], data: [1.0] }' /tmp/build.log || {
        cat /tmp/build.log >&2
        exit 1
    }
    tar -C "$EVCXR_TMPDIR" -cf - target Cargo.lock
    exit
fi
if [ -f /opt/cache/kernel.tar ]; then
    tar -C "$EVCXR_TMPDIR" -xf /opt/cache/kernel.tar
fi
exec evcxr --disable-readline --ide-mode 2>&1
