#!/usr/bin/env bash
set -euo pipefail
SRC="$(cd "$(dirname "$0")" && pwd)"
WORK="${NETLAB_WORK:-$HOME/puri-netlab}"
mkdir -p "$WORK/lab/src"
cp "$SRC/Cargo.toml" "$WORK/lab/"
cp "$SRC/src/main.rs" "$WORK/lab/src/"
cp "$SRC/netpeer.cjs" "$WORK/"
cd "$WORK/lab"
cargo build --release
