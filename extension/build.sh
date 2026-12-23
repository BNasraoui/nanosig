#!/bin/sh
set -eu
case "${1:-}" in
    --blood) mode=blood ;;
    --trigrams) mode=trigrams ;;
    *) mode=model
       NANOSIG_WEIGHTS=$(realpath "${1:-$(dirname "$0")/../model.bin}")
       export NANOSIG_WEIGHTS ;;
esac
cd "$(dirname "$0")"
mkdir -p ../dist
if [ ! -x ../node_modules/.bin/tsc ]; then
    echo 'Run npm ci --ignore-scripts from the repository root first.' >&2
    exit 1
fi
../node_modules/.bin/tsc -p .
if [ "$mode" = blood ]; then
    python3 ../blood/build.py
elif [ "$mode" = model ]; then
    target=wasm32-unknown-unknown
    features=+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext
    export RUSTFLAGS="-C target-feature=$features --remap-path-prefix=$HOME=/build"
    cargo build --manifest-path ../Cargo.toml --offline --locked --target "$target" --release --target-dir ../target
    rustc --remap-path-prefix "$HOME=/build" --target "$target" --edition 2024 --crate-type cdylib -C target-feature="$features" \
        -C opt-level=3 -C lto -C panic=abort -C strip=symbols \
        --extern nanosig="../target/$target/release/libnanosig.rlib" wasm.rs -o ../dist/tiny.wasm
fi
exec python3 package.py "$mode"
