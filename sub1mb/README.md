# NanoSig-Sub1MB (871 KB Zero-Import WebAssembly Style Encoder)

A self-contained, `#![no_std]` WebAssembly (`+simd128`) writing-style encoder that fits in **870.7 KB raw (796.3 KB Brotli)** with **zero runtime dependencies, zero network calls, and ~2.7 MiB linear RAM**.

## Benchmark Results (Official 120-Dataset STEB, 43 Models)

Trained strictly on a STEB-disjoint 9-domain public corpus (verified against a 3.49M-hash blocklist of all STEB datasets) via multi-teacher subspace distillation from `NanoSig-Ettin-150M` + `LUSR` + `StyleDistance` + `LUAR-CRUD` + `STAR` + 64-d linguistic features.

| Metric | `NanoSig-Tiny` (139 KB) | **`NanoSig-Sub1MB` (871 KB WASM)** | Reference Peers |
|---|---:|---:|---|
| **STEB Definitional (43 models)** | #20 (`0.4140`) | **#5 (`0.4693`)** | Beats `DeBERTa-v3-large` 435M (`0.4591`), `STAR` 355M (`0.4542`), `RoBERTa-large` 355M (`0.4514`) |
| **STEB Operational (43 models)** | #32 (`0.3897`) | **#9 (`0.4728`)** | Matches `RoBERTa-large` 355M (`0.4730`), beats `BERT-large` 335M (`0.4606`) & `ModernBERT-large` 395M (`0.4480`) |
| **STEB Probing (46 linguistic traits)** | `0.3540` | **#2 (`0.6038`)** | Behind only `RoBERTa-base` (`0.6132`) |
| **Single-threaded WASM latency** | 0.08–0.10 ms (160B crop) | **0.08 ms** short post / **0.53 ms** medium / **1.65 ms** 3.6 KB essay | Full-document coverage (no 160-byte truncation) |

## Architecture

- **Whole-document signed CRC32 lexical/char-ngram bag** (8,192 Q8 buckets × 64-d, zero-alloc static accumulator)
- **Multi-scale 16-chunk raw UTF-8 byte CNN** (precomputed `conv1` byte LUT + register-blocked SIMD dilated `conv2` + 4-head cross-chunk self-attention)
- **64-d whole-document linguistic / VADES feature front-end** (sentence rhythm, punctuation, contractions, function words, readability, register markers)
- **Fused 256-d unit-normalized embedding** with 3 orthogonal subspaces (`discourse` `0..85`, `register` `85..170`, `author` `170..256`)

## Usage (Node.js / Browser / Extension)

```js
import { readFileSync } from 'node:fs'
import { createSub1MB, cosine } from './sub1mb.mjs'

const model = createSub1MB(readFileSync(new URL('./sub1mb.wasm', import.meta.url)))

const a = model.embed('lol idk tbh, gonna grab coffee rn!! u coming?')
const b = model.embed('However, it is crucial to underscore this comprehensive analysis.')
console.log('cosine:', cosine(a, b))

// Multi-post author profile comparison (use subspace: 'author' for pure idiolect)
const p1 = model.embedCollection(['post 1...', 'post 2...'], { subspace: 'author' })
const p2 = model.embedCollection(['other 1...', 'other 2...'], { subspace: 'author' })
console.log('author similarity:', cosine(p1, p2))
```

In browsers, load directly via `loadSub1MB('/path/to/sub1mb.wasm')`.

## Rebuilding `sub1mb.wasm` From Source

Requires Rust `wasm32-unknown-unknown` target and packed Q8/FP16-scale weights (`PACKED_V1_TURBO`):

```sh
PACKED_V1_TURBO=/path/to/wasm_v3_turbo.bin rustc \
  --edition 2021 --target wasm32-unknown-unknown --crate-type cdylib \
  -C opt-level=s -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols \
  -C target-feature=+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext \
  -C link-arg=-zstack-size=262144 \
  sub1mb.rs -o sub1mb.wasm
```
