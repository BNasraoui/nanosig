#!/bin/sh
set -eu
case "${1:-}" in
    "") mode=tiny ;;
    --trigrams) mode=trigrams ;;
    *) mode=custom
       TINY_WEIGHTS=$(realpath "$1")
       export TINY_WEIGHTS ;;
esac
cd "$(dirname "$0")"
mkdir -p ../dist
if [ "$mode" = custom ]; then
    target=wasm32-unknown-unknown
    export RUSTFLAGS="-C target-feature=+simd128 --remap-path-prefix=$HOME=/build"
    cargo build --manifest-path ../Cargo.toml --offline --locked --target "$target" --release --target-dir ../target
    rustc --remap-path-prefix "$HOME=/build" --target "$target" --edition 2024 --crate-type cdylib -C target-feature=+simd128 \
        -C opt-level=3 -C lto -C panic=abort -C strip=symbols \
        --extern nanosig="../target/$target/release/libnanosig.rlib" wasm.rs -o ../dist/tiny.wasm
fi
exec python3 package.py "$mode"
