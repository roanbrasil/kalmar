#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v cargo >/dev/null; then . "$HOME/.cargo/env"; fi
[[ $(uname -sm) == 'Linux x86_64' ]] || { echo 'Use an x86_64 Linux builder.' >&2; exit 1; }
ctx=$(mktemp -d)
trap 'rm -rf "$ctx"' EXIT
mkdir -p "$ctx/empty" "$ctx/native/bin"
compile_ptx() {
    rustc "+${KALMAR_NIGHTLY:-nightly}" --target nvptx64-nvidia-cuda --emit asm --crate-type lib -C opt-level=3 -C panic=abort crates/kalmar-compute/device/kernels.rs -o "$ctx/device.ptx"
    if grep -Eq '^[[:space:]]*\.extern \.func' "$ctx/device.ptx"; then
        echo "Unresolved external function in CUDA kernels" >&2
        exit 1
    fi
    cp "$ctx/device.ptx" "$1"
}
cargo build --locked -p kalmar-data -p kalmar-compute -p kalmar-server

cp -r "$(rustc +1.88 --print sysroot)" "$ctx/native/rust"
curl -fsSL --retry 3 https://github.com/evcxr/evcxr/releases/download/v0.21.1/evcxr-v0.21.1-x86_64-unknown-linux-gnu.tar.gz -o "$ctx/ev.tgz"
echo "bd9ab662d6b6859a0a196db742e1ade0a287503bb950d6dffbe4f9feda54a7a8  $ctx/ev.tgz" | sha256sum -c -
tar -xzf "$ctx/ev.tgz" -C "$ctx/native/bin" --strip-components=1
test -d "$ctx/native/rust/lib/rustlib/src/rust/library" || { echo 'Install rust-src with rustup component add rust-src --toolchain 1.88'; exit 1; }
if [[ ${1:-} == --cpu || ${1:-} == --native-gpu ]]; then
    if [[ ${1:-} == --native-gpu ]]; then
        mkdir -p .kalmar/runtime/bin
        compile_ptx .kalmar/runtime/bin/kalmar.ptx
        cp target/debug/kalmar-compute .kalmar/runtime/bin/
    fi
    command -v bwrap >/dev/null
    mkdir -p .kalmar/runtime/bin
    cp target/debug/kalmar-data .kalmar/runtime/bin/
    bash notebook/vendor.sh .kalmar/runtime/bin
    cp "$ctx/native/bin/evcxr" .kalmar/runtime/bin/
    if ! .kalmar/runtime/bin/evcxr --version >/dev/null 2>&1; then
        cargo install --locked --version 0.21.1 --root .kalmar/runtime --force evcxr_repl
    fi
    ln -sfn "$(rustc +1.88 --print sysroot)" .kalmar/rust
    bash notebook/cache-cpu.sh
    exit
fi
docker build -t kalmar-rust-base:local -f notebook/image/base.Dockerfile "$ctx/empty"
if [[ ${1:-} == --gpu ]]; then
    compile_ptx "$ctx/native/bin/kalmar.ptx"
fi
bash notebook/assemble.sh "$ctx/native"
