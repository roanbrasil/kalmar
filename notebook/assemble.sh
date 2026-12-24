#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ctx=${1:?prepared directory}
cp Cargo.toml Cargo.lock "$ctx/"
sed -i '/"benchmarks",/d' "$ctx/Cargo.toml"
cp -r crates "$ctx/"
cp -r notebook/samples "$ctx/"
cp notebook/kernel.sh "$ctx/bin/"
cp target/debug/kalmar-{data,compute} "$ctx/bin/"
bash notebook/vendor.sh "$ctx/bin"
echo "rust/lib/rustlib/src" >"$ctx/.dockerignore"
docker build --network none -t kalmar-rust:local -f notebook/image/Dockerfile "$ctx"
