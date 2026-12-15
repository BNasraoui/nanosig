# NanoSig

NanoSig is a lightweight Rust library for **stylometry**, the statistical study of writing style. It compares two collections of text on your device, without sending the text anywhere.

For example, how similar are the writing styles in two sets of forum posts? A single post might contain an unusual phrase or a string of exclamation marks. Across many posts, recurring patterns in punctuation, capitalization and word choice can reveal more about how someone writes.

NanoSig uses a trained model to summarize each collection as a 128-dimensional unit vector. It returns a single similarity score by comparing the two vectors using cosine similarity. Shared topics can also raise the score, so a close match alone cannot establish who wrote the text.

## Browser extension

[Download NanoSig Tiny for Chrome or Brave](https://github.com/BNasraoui/nanosig/releases/download/v0.7.0/nanosig-chrome.zip) · [Setup guide](extension/README.md)

Tiny runs locally through WebAssembly. A separate character-trigram build works without trained weights. The source tree excludes the checkpoint, datasets and reference score tables.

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

For a WebAssembly runtime with SIMD support, enable `simd128` when building the consuming application. The following command builds the library alone.

```sh
RUSTFLAGS="-C target-feature=+simd128" cargo build --offline --release --target wasm32-unknown-unknown
```

Omit the flag for runtimes without SIMD. The extension includes a JavaScript interface in [tiny.mjs](extension/tiny.mjs).

## Compare two collections

With a local packed Tiny checkpoint, run the [example](examples/compare.rs).

```sh
cargo run --offline --release --example compare -- /path/to/tiny.bin
```

Load trusted weights once with `Model::from_bytes`. Pass one to 100 nonblank strings to `embed`, or two such slices to `similarity`. Each post uses up to 160 UTF-8 bytes. Longer posts retain the first and last 80 bytes. The decoder expects the 138,900-byte input-major Q8 layout in [src/weights.rs](src/weights.rs).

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

The collection keeps 2 KiB of encoded values per post plus spare vector capacity. It holds no text. Each refresh recomputes attention across the full collection because a new post can change the contribution of every earlier post. Treat the encoded values as private.

## Privacy

The library has no external dependencies and makes no network requests.

Keep private text, embeddings and model files out of Git. Please use invented examples in public issues and contributions.

## Benchmark the encoder

Run `cargo run --offline --release --example benchmark` for a local timing check using synthetic inputs and weights. Append `-- /path/to/tiny.bin` to use a trusted checkpoint. The benchmark reports median times after warmup. The first column measures a single embedding. The other columns measure the total time to refresh after every post, either rebuilding each prefix or reusing the previous post encodings. All timings exclude weight decoding and text generation.

Each post is encoded independently before attention compares every pair of posts. With the 160-byte limit, encoding work grows linearly with the number of posts and attention work grows quadratically. The encoder computes all four attention scores for one query at a time, so it never stores a full matrix of pair scores.
