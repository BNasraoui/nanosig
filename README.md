# NanoSig

NanoSig is a lightweight Rust library for **stylometry**, the statistical study of writing style. It compares two collections of text on your device, without sending the text anywhere.

For example, how similar are the writing styles in two sets of forum posts? A single post might contain an unusual phrase or a string of exclamation marks. Across many posts, recurring patterns in punctuation, capitalization and word choice can reveal more about how someone writes.

The Rust library and browser extension use **NanoSig-841K** (formerly Sub1MB v3) to summarize each collection as a 256-dimensional unit vector. They compare vectors using cosine similarity. Shared topics can also raise the score, so a close match alone cannot establish who wrote the text.

## Models

| Model | Parameters | Dimensions |
|---|---:|---:|
| [NanoSig-841K](https://huggingface.co/scrubghetti/NanoSig-841K) | 841,024 | 256 |
| [NanoSig-Ettin-150M](https://huggingface.co/scrubghetti/NanoSig-Ettin-150M) | 149,014,272 | 768 |

Use 841K for offline browser or Rust inference. Ettin-150M is a standalone Python model; see its model card for pooling and inference. Compare vectors only within the same model.

## License

The Rust library, browser extension and NanoSig-841K weights are licensed under the [Apache License 2.0](LICENSE). NanoSig's fine-tuning of Ettin is also licensed under Apache 2.0. The original Ettin components retain their MIT license; see the [upstream notice](https://huggingface.co/scrubghetti/NanoSig-Ettin-150M/blob/main/MIT-Ettin.txt).

## Download v0.10.0

- [Chrome and Brave extension (stable Rust)](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig-chrome.zip) — see the [installation and update guide](extension/README.md#install-in-chrome-or-brave).
- [Chrome and Brave extension (experimental Blood)](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig-chrome-blood.zip) — the same local index and scoring logic with a [Blood encoder](blood/README.md).
- Standalone WebAssembly with embedded weights: [Rust](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig.wasm) or [Blood preview](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig-blood.wasm) ([notices](blood/BLOOD-NOTICES.txt)). Pass the file bytes to `createEncoder` in [tiny.ts](extension/tiny.ts).
- [Packed NanoSig-841K weights](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/model.bin) — load with `Model::from_bytes` in Rust.

Both builds reuse saved embeddings between comparisons. The checkpoint is unchanged and v0.8.0 and v0.9.0 vectors remain compatible. The two encoders can differ slightly in floating-point rounding.

Upgrading from v0.7.0? Re-encode any saved vectors from the original texts. The new 256-dimensional embeddings are incompatible with the old 128-dimensional ones.

[Build NanoSig for Chrome or Brave](extension/README.md) with `npm ci --ignore-scripts` and `./extension/build.sh` after installing the Rust WASM target. The build embeds [the v3 checkpoint](model.bin) in a single SIMD WebAssembly module under 1 MB. The extension runs offline.

## Build and test

Use a recent stable Rust toolchain with the 2024 edition.

```sh
cargo test --offline
cargo build --offline --release
```

### Target-specific builds

For a local benchmark, let Rust use the build machine’s CPU instructions. Keep the default target for binaries that need to run on other CPUs.

```sh
RUSTFLAGS="-C target-cpu=native" cargo run --offline --release --example benchmark
```

For a WebAssembly runtime with SIMD support, enable `simd128` (and universal bulk-memory / sign-ext / nontrapping-fptoint instructions) when building the consuming application. The following command builds the library alone.

```sh
RUSTFLAGS="-C target-feature=+simd128,+bulk-memory,+nontrapping-fptoint,+sign-ext" cargo build --offline --release --target wasm32-unknown-unknown
```

Omit the SIMD flags for runtimes without SIMD. The extension's [TypeScript interface](extension/tiny.ts) compiles to `dist/extension/tiny.js` with `npm run build`.

## Compare two collections

Run the [example](examples/compare.rs) with the included checkpoint.

```sh
cargo run --offline --release --example compare -- model.bin
```

Load trusted weights once with `Model::from_bytes`. Pass one to 100 nonblank strings to `embed`, or two such slices to `similarity`. Each post is encoded from the full document using a signed CRC32 lexical/character-ngram bag, 64 whole-document stylometric ratios, and up to 16 multi-scale raw UTF-8 byte chunks with 4-head cross-chunk attention. The decoder expects the 863,954-byte FP16-scale / Q8 layout in [src/weights.rs](src/weights.rs).

The raw cosine ranges from −1 to 1. It measures overlap in the representation. Topic, formatting, repeated phrases and publication date can all affect it. A score of 0.9 does not mean a 90% probability of shared authorship. Do not use a score to establish identity.

## Update a collection as posts arrive

Use `Model::embed` when all posts are available. If you need an updated result after each addition, keep a collection alive and call `push` for each new post.

```rust
let mut collection = model.collection();
collection.push("Rain again!")?;
let first = collection.embed()?;
collection.push("Where did I leave my coat?")?;
let updated = collection.embed()?;
```

The collection keeps only the 1 KiB running sum of normalized post vectors and a count. It holds no text, and each refresh normalizes in O(1) time. Treat the encoded values as private.

## Privacy

The library has no external dependencies and makes no network requests.

Keep private text and embeddings out of Git. Please use invented examples in public issues and contributions.

## Benchmark the encoder

Run `cargo run --offline --release --example benchmark` for a local timing check using synthetic inputs and weights. Append `-- /path/to/model.bin` to use a trusted checkpoint. The benchmark reports median times after warmup. The first column measures a single embedding. The other columns measure the total time to refresh after every post, either rebuilding each prefix or reusing the previous post encodings. All timings exclude weight decoding and text generation.

Each post is encoded independently into a unit-normalized 256-dimensional vector and averaged across the collection, so encoding work grows linearly with the number of posts and incremental updates are O(1).
