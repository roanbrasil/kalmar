#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
# A launcher without device nodes must not capture a desktop session with CUDA access.
session=saturn-local
port=8863
if [[ -c /dev/nvidiactl && -c /dev/nvidia0 && ${KALMAR_CUDA_BACKEND:-} != docker ]]; then
    session=saturn-nvidia
    port=8864
fi
export KALMAR_SESSION=${KALMAR_SESSION:-$session}
export KALMAR_PORT=${KALMAR_PORT:-$port}
if [[ ${1:-} == --remote ]]; then
    export KALMAR_SPARK_CHECKS=1 KALMAR_MODELS=1 KALMAR_CUSTOM_URLS=1
    shift
fi
[[ $KALMAR_SESSION =~ ^[a-zA-Z0-9_-]+$ && $KALMAR_PORT =~ ^[0-9]+$ ]] || exit 2
mkdir -p .kalmar
file=".kalmar/$KALMAR_SESSION.url"
if [[ $KALMAR_SESSION == "$session" && ! -e .kalmar/$session.json ]]; then
    for prior in saturn-local rustbook saturn-sparks saturn-rustbook; do
        if [[ -s .kalmar/$prior.json ]]; then
            cp -n ".kalmar/$prior.json" ".kalmar/$session.json"
            break
        fi
    done
fi
open_browser() {
    if ! xdg-open "$1" >".kalmar/$KALMAR_SESSION.browser.log" 2>&1; then
        echo "Open the private URL stored in $file" >&2
    fi
}
if [[ -f $file ]] && grep -Eq "^http://127\\.0\\.0\\.1:$KALMAR_PORT/#[a-zA-Z0-9-]+$" "$file" &&
   curl -fsS --max-time 2 -X POST -H "x-kalmar-key: $(cut -d '#' -f2 "$file")" "http://127.0.0.1:$KALMAR_PORT/api/load" >/dev/null 2>&1; then
    url=$(cat "$file")
    # Let the browser confirm a destructive switch on a live session.
    if [[ ${1:-} == --gpu ]]; then
        url="${url%%#*}?device=gpu#${url#*#}"
    fi
    open_browser "$url"
    exit 0
fi
tmp=$(mktemp .kalmar/session.XXXXXX)
trap 'rm -f "$tmp"' EXIT
bash notebook/start.sh "$@" >"$tmp" &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' INT TERM EXIT
for _ in {1..100}; do
    if [[ -s $tmp ]]; then
        mv "$tmp" "$file"
        echo "Kalmar Saturn Rustbook · mantenha este terminal aberto. Link privado em $file"
        open_browser "$(head -1 "$file")"
        wait "$pid"
        exit
    fi
    kill -0 "$pid" || { rm -f "$tmp"; exit 1; }
    sleep .1
done
rm -f "$tmp"
exit 1
