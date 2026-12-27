#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v cargo >/dev/null; then . "$HOME/.cargo/env"; fi
cargo test --locked --workspace
python3 -B notebook/tests/warp_compare.py --cpu-only
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo build --locked -p kalmar-server
dir=$(mktemp -d)
export KALMAR_SESSION="test-$$" KALMAR_PORT="${KALMAR_PORT:-18844}"
bash notebook/start.sh "${1:---cpu}" >"$dir/url" &
pid=$!
cleanup() {
    if [[ -s "$dir/url" ]]; then request stop '' >/dev/null || true; fi
    kill "$pid" 2>/dev/null || true
    rm -f ".kalmar/$KALMAR_SESSION.json"{,.lock}
    rm -rf "$dir"
}
trap cleanup EXIT
request(){
    sed 's/^.*#/x-kalmar-key: /' "$dir/url" | curl "${@:3}" --max-time 150 -fsS -H @- --data-binary "$2" "http://127.0.0.1:$KALMAR_PORT/api/$1"
}
for _ in {1..50}; do [[ -s "$dir/url" ]] && break; sleep 0.1; done
test -s "$dir/url"
request run 'let a: Tensor = Tensor::from_vec(vec![2,1,2],vec![1.,2.,3.,4.])?;' |grep -F '"ok":true'
request vars '' |grep -F 'a: Tensor'
request run 'a.batch_matmul(&a.permute(&[0,2,1])?)?' |grep -F '[5.0, 25.0]'
request run 'table("/data/data/energy.parquet")?;' |grep -F '@table'
request run 'let invalid = ;' |grep -F '"ok":false'
if [[ ${1:-} == --gpu ]]; then
    request run 'gpu("all",37)?;' |grep -F 'cuDNN'
fi
request upload 'x,y' -H 'x-file: sample.csv' | grep -F 'sample.csv'
request files '' | grep -F '"size":3'
test "$(request readfile 'sample.csv')" = 'x,y'
if request readfile '../sample.csv' 2>/dev/null; then exit 1; fi
request deletefile 'sample.csv' | grep -F 'null'
test "$(request files '')" = '[]'
request stop '' >/dev/null
request vars '' |grep -F '"out":""'
