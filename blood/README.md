# NanoSig-841K in Blood (experimental)

`dist/blood.wasm` implements the existing `extension/tiny.ts` interface:
`memory`, `width`, `reserve`, `embed`, `embed_post`, and zero host imports. Pass its bytes
directly to `createEncoder`. The default extension build still uses Rust.

Inference, feature extraction and weight decoding are in Blood. `abi.c` holds
the embedded data and persistent buffers and adapts Blood's slice arguments to
the extension's synchronous interface. The input uses the free tail of Wasm
memory, so keep the Blood code allocation-free. `build.py` pins the checkpoint
and packs the categories from `src/lexicon.rs` into a single lookup table.

For the controlled comparison, see [Blood vs matched Rust](COMPARISON.md).
The Rust column below is the original extension encoder, before applying the
same algorithm and memory-layout changes to Rust.

The historical encoder timings below and in `COMPARISON.md` predate the
`embed_post` export. Blood runtime [notices](BLOOD-NOTICES.txt) accompany the preview.

## Selected build

The default combines SIMD across attention heads with reusable scratch buffers
(`fixed-heads-scratch`). In the final paired run it saved 1.3–4.3% of warm
latency relative to the previous `split` build for 2,642 additional bytes.
The small differences are specific to this machine and runtime.

| Input | Rust SIMD | Previous Blood | Selected Blood | Speedup vs Rust |
|---|---:|---:|---:|---:|
| Short multilingual post | 0.0813 ms | 0.0683 ms | 0.0667 ms | 1.22× |
| 512 bytes | 0.3382 ms | 0.2741 ms | 0.2624 ms | 1.29× |
| 4 KiB repeated prose | 1.7379 ms | 1.2264 ms | 1.1960 ms | 1.45× |
| 4 KiB source code | 1.8104 ms | 1.2960 ms | 1.2796 ms | 1.41× |
| 20 mixed-length posts | 4.2122 ms | 3.1960 ms | 3.1473 ms | 1.34× |

| Module | Raw bytes | gzip -9 | Warm linear memory |
|---|---:|---:|---:|
| Rust `tiny.wasm` | 975,928 | 852,361 | 4,194,304 |
| Blood `blood.wasm` (O3) | 910,222 | 833,070 | 2,949,120 |
| Blood `blood-s.wasm` (Os) | 893,237 | 828,438 | 2,949,120 |
| Blood `blood-z.wasm` (Oz) | 894,583 | 828,871 | 2,949,120 |

All three profiles exactly matched `split` on 831 collections. This port
tiles dense weights in 32-output blocks, processes convolution branches
separately and skips query/key projections for single-chunk inputs. The
measurements compare implementations, not just compilers.

## Reproduce

From the NanoSig repository root, with [Blood 0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19),
Clang and wasm-ld 19.1.1, Python 3, and Binaryen 132 (`wasm-metadce`) on PATH:

```sh
python3 blood/build.py
python3 blood/build.py --opt s
./extension/build.sh --blood  # also requires the extension's npm dependencies
```

For the comparison, use Node 22 and the Rust SIMD build from `./extension/build.sh`
(see the [extension instructions](../extension/README.md)). That build supplies
`dist/tiny.wasm` and `dist/extension/tiny.js`.

```sh
node blood/compare.mjs --stress --bench
node blood/compare.mjs s --bench
```

Omit `--bench` to run parity checks only. `--stress` expands the 63 standard
comparisons to 831, exercising all chunk counts, repeated calls and long/short
input transitions. To compare several saved artifacts, pass the suffixes
of `dist/blood-*.wasm` in order (`3` selects `dist/blood.wasm`):

```sh
node blood/compare.mjs split heads shapes fixed-scratch math --stress --bench
```

`--opt z` and `compare.mjs z` also work. Wasm target and linker integration follow
[first-blood](https://github.com/southpolesteve/first-blood)'s `cdylib` example.
The linker hook adds the ABI shim, then `wasm-metadce` drops unused exports.

## Optimization trials

Local Linux x86-64, i7-7700K, Node 22.22.0 / V8 12.4, NanoSig `ca26430`.
Warm milliseconds per collection, including UTF-8 conversion and copies,
excluding instantiation and weight decoding. Median of 21 timed batches after
warmup, rotating run order. Each variant below starts from the O3 `split`
baseline (`@inline(never)` on `chunks`, `style` and `bag`).

| Variant | Bytes | Short | 512 B | 4 KiB | 4 KiB source | 20 posts |
|---|---:|---:|---:|---:|---:|---:|
| Rust SIMD | 975,928 | 0.0840 | 0.3399 | 1.6544 | 1.8534 | 4.3396 |
| split | 907,580 | 0.0707 | 0.2621 | 1.1877 | 1.3099 | 3.2565 |
| heads | 908,668 | 0.0701 | 0.2611 | 1.1701 | 1.2915 | 3.2579 |
| shapes | 907,399 | 0.0737 | 0.2740 | 1.2521 | 1.3714 | 3.3995 |
| fixed-scratch | 910,117 | 0.0687 | 0.2594 | 1.1877 | 1.3071 | 3.2268 |
| math | 907,856 | 0.0710 | 0.2618 | 1.1788 | 1.3003 | 3.2644 |
| conv | 912,233 | 0.0740 | 0.2802 | 1.2765 | 1.3978 | 3.4542 |
| fixed-heads-scratch-math | 912,381 | 0.0695 | 0.2605 | 1.1837 | 1.3012 | 3.2269 |

- `heads`: interleave query and key weights by channel at decode time. One
  `f32x4` accumulator computes all four dot products in the original order.
- `shapes`: compile seven fixed-shape projection functions from one inlined
  kernel. Smaller by 181 bytes but slower on every workload. `conv` instead
  reads five strided groups directly, avoiding the tap copy; also slower.
- `fixed-scratch`: reuse per-instance storage for word keys, bucket visit order,
  and a shared chunk-state / bucket-accumulator buffer. Initialize only live
  entries. Linear memory stayed at 45 Wasm pages.
- `math`: SIMD GELU and softmax with a range-reduced degree-seven exponential
  for nonpositive arguments. Too little benefit to justify custom math.

All these builds matched `split` on the 831 test collections (maximum component
delta zero, worst deviation from Rust `1.05e-7` or less). This is empirical,
not a guarantee for arbitrary inputs. A separate all-four run took 3.3830 ms
versus 3.2437 ms for `split` on 20 posts. Small differences can vary by run.

Every variant embeds the same 863,954-byte `model.bin` and has zero imports.
The suite also checks invalid input, UTF-8, chunk and sampling boundaries,
the lexicon, a full word table, memory growth and collections up to 100 posts.
