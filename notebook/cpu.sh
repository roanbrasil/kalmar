#!/usr/bin/env bash
set -euo pipefail
root=$PWD
mkdir -p .kalmar/cache
session=$1
accel=()
if [[ ${2:-run} == cuda ]]; then
    paths=()
    for device in /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia[0-9]*; do
        if [[ -c $device ]]; then accel+=(--dev-bind "$device" "$device"); fi
    done
    shift 2
    for dir in "$@"; do
        dest=/gpu/${#paths[@]}
        accel+=(--ro-bind "$dir" "$dest")
        paths+=("$dest")
    done
    accel+=(--setenv LD_LIBRARY_PATH "$(IFS=:; echo "${paths[*]}")")
    set -- "$session" run
fi
if [[ -n ${KALMAR_STORAGE_DIR:-} && ${2:-run} != prepare ]]; then
    accel+=(--bind "$KALMAR_STORAGE_DIR" /checkpoints)
fi
exec bwrap --new-session --unshare-all --clearenv \
 --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
 --ro-bind /etc/alternatives /etc/alternatives --dev /dev "${accel[@]}" --proc /proc --tmpfs /tmp --chdir /tmp \
 --ro-bind "$root/.kalmar/runtime" /opt/runtime --symlink runtime/bin /opt/bin \
 --ro-bind "$root/.kalmar/cache" /opt/cache --ro-bind "$root/notebook/kernel.sh" /opt/kernel.sh \
 --ro-bind "$(readlink -f .kalmar/rust)" /opt/rust --tmpfs /opt/rust/lib/rustlib/src \
 --ro-bind "$root/benchmarks" /opt/kalmar/benchmarks --ro-bind "$root/crates" /opt/kalmar/crates --ro-bind "$root/Cargo.toml" /opt/kalmar/Cargo.toml \
 --ro-bind "$root/notebook/samples" /data --ro-bind "$root/.kalmar/$1" /uploads \
 --setenv CARGO_HOME /opt/bin/cargo-home --setenv HOME /tmp --setenv PATH /opt/bin:/opt/rust/bin:/usr/bin:/bin --setenv CARGO_NET_OFFLINE true \
 --setenv KALMAR_DEVICE_EVENTS 1 --setenv CARGO_BUILD_JOBS 2 --setenv CARGO_PROFILE_DEV_DEBUG 0 \
 /bin/sh /opt/kernel.sh "${2:-run}"
