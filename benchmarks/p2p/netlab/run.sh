#!/usr/bin/env bash
set -euo pipefail
WORK="${NETLAB_WORK:-$HOME/puri-netlab}"
OUT="$1"; shift
exec "$WORK/lab/target/release/puri-netlab" "$(command -v node)" "$WORK/netpeer.cjs" "$WORK/node" "$OUT" "$@"
