#!/bin/sh
set -eu
if [ "$#" -gt 0 ]; then
    TINY_WEIGHTS=$(realpath "$1")
    export TINY_WEIGHTS
fi
cd "$(dirname "$0")"
mkdir -p ../dist
if [ "$#" -gt 0 ]; then
    target=wasm32-unknown-unknown
    export RUSTFLAGS="-C target-feature=+simd128"
    cargo build --manifest-path ../Cargo.toml --offline --locked --target "$target" --release --target-dir ../target
    rustc --target "$target" --edition 2024 --crate-type cdylib -C target-feature=+simd128 \
        -C opt-level=3 -C lto -C panic=abort -C strip=symbols \
        --extern nanosig="../target/$target/release/libnanosig.rlib" wasm.rs -o ../dist/tiny.wasm
fi
python3 - "$#" <<'PY'
import sys
from zipfile import ZipFile, ZIP_DEFLATED

files = """manifest.json background.js panel.html panel.css panel.mjs
collect.mjs context.mjs files.mjs library.mjs score.mjs tiny.mjs
interpret.mjs backgrounds.mjs adapters/index.mjs adapters/hn.mjs
adapters/linkedin.mjs adapters/reddit.mjs adapters/x.mjs
icons/16.png icons/32.png icons/48.png icons/128.png""".split()
with ZipFile('../dist/nanosig-chrome.zip', 'w', ZIP_DEFLATED) as output:
    for path in files:
        output.write(path)
    if int(sys.argv[1]):
        output.write('wasm.mjs', 'engine.mjs')
        output.write('../dist/tiny.wasm', 'tiny.wasm')
    else:
        output.write('engine.mjs')
        output.write('trigrams.mjs')
PY
