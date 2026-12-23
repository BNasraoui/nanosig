# NanoSig-841K: matching Rust to Blood

These historical measurements used the four-export Wasm interface. Rebuilding
now includes `embed_post`.

**Most of the original inference gap was portable.** On this machine the
faster matched Rust implementation recovered 67–82% of the original latency
gap, depending on input. Blood still took 6.4–7.7% less warm inference time
than that Rust build at O3. The two matched implementations used the same
linear memory, and Blood saved less than 1% of the module size. Rust compiled
more quickly.

## Results

Warm milliseconds per collection, medians of 21 batches. The explicit Rust
kernel uses the same eight named SIMD accumulators as Blood. The indexed Rust
variant keeps eight accumulators in an array and lets LLVM unroll the loop.
The percentage column is `1 - Blood / Rust indexed`. Gap recovered is
`(original - indexed) / (original - Blood)`, a comparison of these builds,
not a causal attribution to a language.

| Input | Original Rust | Rust explicit | Rust indexed | Blood | Latency saved vs indexed |
|---|---:|---:|---:|---:|---:|
| Short multilingual post (84 bytes) | 0.0832 | 0.0782 | 0.0735 | 0.0688 | 6.4% |
| 512 bytes, repeated prose | 0.3330 | 0.2974 | 0.2754 | 0.2568 | 6.8% |
| 4 KiB, repeated prose | 1.6098 | 1.3476 | 1.2516 | 1.1620 | 7.2% |
| 4 KiB, source code | 1.8164 | 1.4779 | 1.3793 | 1.2817 | 7.1% |
| 20 mixed-length posts | 4.2615 | 3.7163 | 3.4567 | 3.1916 | 7.7% |

Against explicit Rust the O3 Blood latency reduction was 12.0–14.1%. How the
loop is written matters: the indexed form was faster at O3, but the size
profiles left it as a loop. For the size comparison both languages use
explicit accumulators. At Os, Rust was slightly faster on these workloads.

| Module | Raw bytes | gzip -9 | Linear memory (pages) | Instance + first embed (ms) | Warm 20 posts (ms) |
|---|---:|---:|---:|---:|---:|
| Original `tiny.wasm` | 975,928 | 852,361 | 64 | 1.7230 | 4.2615 |
| O3 `rust-3.wasm` | 914,652 | 835,105 | 45 | 1.6031 | 3.7163 |
| O3 `rust-indexed-3.wasm` | 917,899 | 836,218 | 45 | 1.6384 | 3.4567 |
| O3 `blood.wasm` | 910,222 | 833,070 | 45 | 1.6250 | 3.1916 |
| Os `rust-s.wasm` | 898,772 | 831,335 | 45 | 2.2307 | 4.2124 |
| Os `blood-s.wasm` | 893,237 | 828,438 | 45 | 1.7871 | 4.2818 |
| Oz `rust-z.wasm` | 901,250 | 832,263 | 45 | 2.2487 | 6.1631 |
| Oz `blood-z.wasm` | 894,583 | 828,871 | 45 | 2.3878 | 4.5619 |

All matched modules passed 831 comparisons against the original Rust
encoder, including input reuse and chunk boundaries. Rust's maximum absolute
component difference was zero; Blood's was 1.0431e-7, below the 1e-5 limit.

**Runtime sensitivity.** The tables use V8's optimizing compiler from the
start, with lazy compilation disabled. In a default-tiering four-module run,
20 posts took 4.217 ms original, 3.693 ms explicit Rust, 3.416 ms indexed Rust
and 3.148 ms Blood. In a separate default-tiering eight-module run, the same
indexed binary slowed sharply after the short workload (7.143 ms for 20
posts). The cause was not established. Pinning the compiler tier removes
one source of variability; these are local Node timings, not browser guarantees.
For the fixed-tier 20-post run the middle 50% of samples spanned 3.452–3.465
ms indexed Rust and 3.180–3.199 ms Blood.

### Corpus scaling

The paired corpus run uses the 2023 reference side of the local Hacker News
`bigref_pool.json` (SHA-256 `2256756fe3297197cbe16cf60742b6c7d9af76b49de18a3984669b09a4a90e84`).
It has 100 cleaned comments from each of 3,984 authors in file order, all
distinct, selected for 30–280 characters. These are short posts: 139.6 UTF-8
bytes on average, 132 median, 260 at the 95th percentile.

| Posts processed | Blood O3 | Rust indexed O3 |
|---:|---:|---:|
| 1,000 | 0.098 s | 0.106 s |
| 10,000 | 1.005 s | 1.081 s |
| 50,000 | 5.095 s | 5.522 s |
| 100,000 | 10.211 s | 11.062 s |
| 200,000 | 20.433 s | 22.134 s |
| 300,000 | 30.575 s | 33.120 s |
| 398,400 | 40.484 s | 43.850 s |

Both scaled approximately linearly in this single paired pass. Blood took
7.7% less time overall (9,841 vs 9,086 posts/second). Across consecutive
quarters of 99,600 posts, Blood averaged 102.1, 102.3, 101.3 and 100.8 µs
per post. Mean input size stayed within 139–140 bytes per quarter, rounded.
The maximum absolute component difference between the two was 3.28e-7.

After 2,000 warmup calls per encoder, each comment gets its own 256-dimensional
vector from each O3 build. The harness alternates which build goes first every
100 comments and sums the time inside each build's loop. It checks every
component outside the timer, retaining one block of results. Loading the
corpus, model startup, similarity scoring and storing an index are excluded.
The CSV contains cumulative counts, input bytes and milliseconds for each
engine. To run with the same corpus or a JSON array of strings:

```sh
node --no-liftoff --no-wasm-lazy-compilation blood/corpus.mjs ../data/bigref_pool.json > dist/corpus.csv
```

### O3 compile and link

Median wall seconds, six builds each. Both conditions start with fresh project
outputs. Clearing the toolchain cache is especially costly for Blood.

| Toolchain cache | Rust explicit | Blood |
|---|---:|---:|
| Existing cache | 0.686 | 1.628 |
| Fresh `XDG_CACHE_HOME` per run | 0.604 | 8.895 |

These measure source to Wasm, not V8's compilation of Wasm. Fresh-cache Blood
times ranged from 8.04 to 16.11 s; Rust ranged from 0.54 to 0.85 s. The two
cache conditions were separate runs, so small differences between them
should not be interpreted as a cache speedup.

A separate pair of Blood `--self-profile` runs used new project stores and
one initially empty XDG cache. The `select` stage fell from 9.467 s (85% of
11.128 s) to 0.008 s (of 1.540 s). The cache contained 81 MiB under
`blood/k2-std`, including `std.front` and `memo.pack`. Clang and linking
together still took 1.177 s on the second run. Rust uses its installed
target libraries even with an empty XDG cache, so the cold comparison
includes different standard library setup costs.

## What was controlled

The control is a separate Rust port of the tuned Blood encoder in
[`rust/`](rust/encoder.rs), built directly with `rustc`. The released
`dist/tiny.wasm` is the reference for correctness and historical performance.
Only the two matched builds are used to compare toolchains.

- Same `abi.c` object, embedded checkpoint (863,954 bytes) and category
  lookup table. Both export only `memory`, `reserve`, `embed`, `width` and
  have no imports. Both use a 384 KiB stack and the same reusable buffers.
- Same Q8/FP16 decoder, fused byte lookup, 32-output tiles with eight explicit
  four-lane accumulators, convolution branch order, interleaved Q/K heads,
  single-chunk shortcut, signed sparse bag and style feature order.
  `chunks`, `style` and `bag` are out of line in both builds.
- Same f32 accumulation order, no relaxed SIMD or fused multiply-add.
  Each language supplies its own UTF-8 validation, `exp` and `log1p`.
  Rust uses 32-bit `usize` for most slice indices and release arithmetic;
  Blood uses 64-bit indices and checked arithmetic except in functions
  marked `@overflow(wrap)`. The Rust SIMD wrappers check slice lengths
  before unaligned loads and stores.
- Release `wasm32-unknown-unknown`, SIMD128, ThinLTO, matching `3`, `s`
  or `z` optimization requests, `wasm-ld` 19.1.1, stripped symbols and
  the same `wasm-metadce` pass. Rust uses one codegen unit and `panic=abort`.
  Optimization levels are compiler requests, not guarantees of identical
  code generation. Remaining differences include compiler backends,
  standard libraries and runtime support.

## Reproduce

Run from the NanoSig root. Use the [Blood setup](README.md#reproduce) and
`rustup target add wasm32-unknown-unknown`. The original extension build
provides `dist/tiny.wasm` and `dist/extension/tiny.js`. On the measurement
machine: Linux x86-64, Intel i7-7700K, Blood 0.0.19, Rust 1.98.1 (LLVM
22.1.8), Clang/LLD 19.1.1, Binaryen 132, Node 22.22.0 / V8 12.4.

```sh
python3 blood/build.py --engine both --trials 6
python3 blood/build.py --engine both --trials 6 --reuse-cache
python3 blood/build.py --engine rust-indexed
python3 blood/build.py --engine both --opt s
python3 blood/build.py --engine both --opt z
node blood/compare.mjs 3 rust-3 rust-indexed-3 s rust-s z rust-z --stress
node --no-liftoff --no-wasm-lazy-compilation blood/compare.mjs 3 rust-3 rust-indexed-3 s rust-s z rust-z --bench --spread
node blood/compare.mjs 3 rust-3 rust-indexed-3 --stress --bench --spread
```

Clean-build timing alternates compiler order and measures subprocess wall
time through linking. Each trial uses a fresh output directory,
a new Blood store with the object cache disabled, and no Rust incremental
build. Without `--reuse-cache`, the XDG cache is also isolated per invocation.
Both toolchains use their installed standard libraries. The common
header generator, Clang wrapper compilation and Binaryen step are excluded.

`compare.mjs` checks exports, validation, reuse after errors and vector
components before timing. Startup measures a new instance and first one-byte
embedding from a precompiled module, including model decode. Warm inference
includes JS validation, UTF-8 encoding, input and output copies and inference.
It excludes file loading, Wasm compilation and worker startup. Each median
uses 21 measurements after warmup with rotating order. Memory is allocated
Wasm linear memory after one embedding, not process RSS or peak memory.
