#!/usr/bin/env bash
set -euo pipefail
# Keep the offline REPL dependency closure separate from server and CUDA tooling.
cd "$(dirname "$0")/.."
dest=$(realpath "${1:?kernel bin directory}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/crates" "$dest/cargo-home"
cp -r crates/kalmar-{core,ml,metrics,notebook,stats,tensor,track,viz} "$tmp/crates/"
cp Cargo.lock "$tmp/"
{ echo '[workspace]'; echo 'members = ["crates/*"]'; echo 'resolver = "2"'; sed -n '/^\[workspace.package\]/,$p' Cargo.toml; } > "$tmp/Cargo.toml"
cargo vendor --offline --manifest-path "$tmp/Cargo.toml" "$dest/vendor" >/dev/null
cat > "$dest/cargo-home/config.toml" <<'CONFIG'
[source.crates-io]
replace-with = "kernel"
[source.kernel]
directory = "/opt/bin/vendor"
CONFIG
