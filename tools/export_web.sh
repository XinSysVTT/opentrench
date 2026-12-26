#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p build/web

echo "=== Building OpenTrench WASM (wasm32-unknown-unknown release) ==="
RUSTFLAGS='--cfg getrandom_backend="wasm_js"' cargo rustc --release --target wasm32-unknown-unknown --lib --crate-type cdylib

echo "=== Generating JS/WASM bindings with wasm-bindgen ==="
rm -f build/web/opentrench*
wasm-bindgen \
  --target web \
  --no-typescript \
  --out-dir build/web \
  --out-name opentrench \
  target/wasm32-unknown-unknown/release/opentrench.wasm

cp web/index.html build/web/index.html
echo "=== Ready to play in browser: ==="
echo "python3 -m http.server 8080 --directory build/web"
