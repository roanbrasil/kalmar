#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
ctx=${1:?prepared directory}
cp Cargo.toml Cargo.lock "$ctx/"
cp -r crates "$ctx/"
cp -r notebook/samples "$ctx/"
cp target/debug/kalmar-{data,compute} "$ctx/bin/"
docker build --network none -t kalmar-rust:local -f notebook/image/Dockerfile "$ctx"
