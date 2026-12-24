#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
export KALMAR_SESSION=${KALMAR_SESSION:-saturn-rustbook}
export KALMAR_PORT=${KALMAR_PORT:-8857}
[[ $KALMAR_SESSION =~ ^[a-zA-Z0-9_-]+$ && $KALMAR_PORT =~ ^[0-9]+$ ]] || exit 2
mkdir -p .kalmar
file=".kalmar/$KALMAR_SESSION.url"
if [[ -f $file ]] && grep -Eq "^http://127\\.0\\.0\\.1:$KALMAR_PORT/#[a-zA-Z0-9-]+$" "$file" &&
   curl -fsS --max-time 2 -X POST -H "x-kalmar-key: $(cut -d '#' -f2 "$file")" "http://127.0.0.1:$KALMAR_PORT/api/load" >/dev/null 2>&1; then
    exec xdg-open "$(cat "$file")"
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
        xdg-open "$(head -1 "$file")" || true
        wait "$pid"
        exit
    fi
    kill -0 "$pid" || { rm -f "$tmp"; exit 1; }
    sleep .1
done
rm -f "$tmp"
exit 1
