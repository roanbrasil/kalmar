#!/usr/bin/env bash
set -euo pipefail
root=$PWD
exec bwrap --new-session --unshare-all --clearenv \
 --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
 --ro-bind /etc/alternatives /etc/alternatives --dev /dev --proc /proc --tmpfs /tmp --chdir /tmp \
 --ro-bind "$root/.kalmar/runtime" /opt/runtime --symlink runtime/bin /opt/bin \
 --ro-bind "$(readlink -f .kalmar/rust)" /opt/rust \
 --ro-bind "$root/benchmarks" /opt/kalmar/benchmarks --ro-bind "$root/crates" /opt/kalmar/crates --ro-bind "$root/Cargo.toml" /opt/kalmar/Cargo.toml \
 --ro-bind "$root/notebook/samples" /data --ro-bind "$root/.kalmar/$1" /uploads \
 --setenv CARGO_HOME /opt/bin/cargo-home --setenv HOME /tmp --setenv PATH /opt/bin:/opt/rust/bin:/usr/bin:/bin --setenv CARGO_NET_OFFLINE true \
 --setenv CARGO_BUILD_JOBS 2 --setenv CARGO_PROFILE_DEV_DEBUG 0 \
 /bin/sh -c 'exec evcxr --disable-readline --ide-mode 2>&1'
