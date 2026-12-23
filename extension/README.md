# NanoSig for Chromium

Build a local library of writing samples, compare collections and see how much the result depends on the posts you choose. The extension runs [NanoSig-841K](https://huggingface.co/scrubghetti/NanoSig-841K) entirely on your device. Similar topics, stock phrases and changes in writing over time can all affect the result. It cannot establish who wrote a post.

## Install in Chrome or Brave

1. [Download NanoSig v0.10.0](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig-chrome.zip) and unzip it into a fresh folder. The model is included.
2. Open `chrome://extensions` or `brave://extensions` in browser version 116 or later and enable **Developer mode**.
3. Choose **Load unpacked** and select the folder containing `manifest.json`.

**Updating an existing installation?** Export your collections as a backup first. Replace the contents of the existing unpacked folder at the same path, click **Reload** on NanoSig's extension card and reopen the panel. Loading a different folder can create a separate extension with an empty library.

**Trying the [Blood preview](https://github.com/BNasraoui/nanosig/releases/download/v0.10.0/nanosig-chrome-blood.zip)?** Unzip it into a separate folder and follow the same installation steps to keep a separate library. Use Export JSON and Import file to copy selected collections. Chrome labels the preview “NanoSig (Blood preview)”.

## Build from source

Use stable Rust, Node.js 22 with npm, Python 3 and a POSIX shell. From the repository root, install the WebAssembly target and development tools once, then build offline. The build embeds `model.bin` in the extension.

```sh
rustup target add wasm32-unknown-unknown
npm ci --ignore-scripts
./extension/build.sh
python3 -m zipfile -e dist/nanosig-chrome.zip dist/unpacked
```

Load `dist/unpacked` using steps 2 and 3 above. Reload the extension and reopen its panel after updates.

`npm run check` checks the extension and tests in strict TypeScript mode, including indexed access and optional properties. `npm run build` emits browser ES modules in `dist/extension/`. The packaging script includes only reviewed files. TypeScript and the Chrome and Node type definitions are development dependencies; the extension ships no third-party JavaScript.

`panel.ts` handles navigation, `views/` renders panel screens, and `adapters/` reads supported profile pages. `score.ts` handles worker messages; `scoring/` contains the comparison logic and worker client. Node types are available only to the tests.

## Try it locally

1. Click the toolbar icon on an X profile, Reddit user comments page, LinkedIn activity page or Hacker News user threads page.
2. Scan loaded posts or start scrolling where supported. Review the selection and save it. You can also paste text, import one sample per line, or import NanoSig JSON and supported Discord or Telegram exports.
3. Highlight text and use the context menu to add it, compare it with one collection or rank your library. For a more useful comparison, save two collections and choose one as the source in Compare.

## Local indexing

The model build indexes saved collections automatically in the background. On install, browser startup and library changes it checks the saved samples against the local index. Adding a sample only requires neural inference for new, distinct cleaned text in that collection. A change to the Wasm encoder or its embedded weights invalidates the index.

Library ranking reuses collection fingerprints. Individual comparisons, random regroupings and group stability checks reuse the underlying post vectors (1 KiB each). The worker still checks the input and performs the statistical comparisons. To reproduce the original scores exactly after edits, it combines vectors in sorted order using the same balanced batches as the model. If indexing is incomplete or unavailable, comparisons compute missing vectors on demand.

Only saved samples enter the index. Exports contain the original text, not the index. After a successful comparison the panel keeps the worker warm for up to one minute. Navigating away from a running comparison still cancels it.

## Input limits

Each sample can contain up to 32,768 UTF-16 units (most characters count as one, some emoji as two). Each corpus can hold 2,000 samples. Split longer samples before adding them; NanoSig rejects oversized inputs instead of truncating them.

Imports accept files up to 8 MB. Chat exports can contain up to 10,000 messages from up to 250 senders, with at most 2,000 samples per sender before deduplication. Very deeply nested or complex JSON is rejected before decoding.

An import or comparison can include up to 4 million UTF-16 units of sample text. Comparisons are limited to 10,000 samples in total and stop after 15 seconds. If a comparison times out, try smaller collections.

## What the result means

NanoSig runs in a local WebAssembly worker. It combines whole-post writing statistics and vocabulary with up to 16 windows of 160 UTF-8 bytes. For longer posts, the windows are spaced across the text. The v3 build uses random regrouping because reference percentiles are specific to the model that produced them.

<!-- Calibration notes for the previous checkpoint, not used by v3.
The local reference tables compare different accounts with similar vocabulary and post lengths. Each platform has 78 combinations of collection sizes from 10 to 100. Between measured sizes, the panel uses the least unusual band among the surrounding combinations. The percentage describes the reference pairs. It does not predict a false-alarm rate on another community.

On Reddit, “Unusual overlap” requires a score above the 99.75th percentile of all applicable reference groups. In tests across three other communities at 50 posts per side, about 0.24% of difficult different-account comparisons and 26% of same-account comparisons crossed that threshold, averaging the communities equally. Accounts appear in multiple pairs.

On X the panel gives context only. New X samples differed too much from the reference data for a reliable rare-overlap label. When a large share of the same character sequences recurs across posts, the panel flags repeated wording instead. Text with fewer than 90% basic Latin letters among its letters uses the regrouping test on X.

-->

The optional trigram build counts overlapping three-character sequences in up to 4,096 UTF-16 code units per post. It hashes them into 4,096 bins, takes square roots of relative frequencies and compares unit vectors with cosine similarity. The result is sensitive to vocabulary.

* **Two collections** use every distinct post after removing links, mentions, platform references and shared text. Each needs at least ten posts. Above 100 posts, the encoder processes balanced batches and combines their vectors in proportion to batch size. The worker compares the original split to up to 199 random regroupings of the same sizes. It stops early when the result can no longer be significant at 5%. Failure to separate the groups is inconclusive.
* **Library ranking** uses all distinct posts in each collection. Exact copies across collections can affect ranking. Open a pair for the shared-text check. The separate group stability view removes shared text and counts first places over repeated draws of ten posts. Draws can overlap.
* **One sample** compares its average similarity to other samples against the same measure for every saved example, excluding an exact copy. It needs ten distinct references. This is a relative ranking within one collection.

## Other builds

With the [Blood toolchain](../blood/README.md#reproduce) on PATH, run `./extension/build.sh --blood` to build `dist/nanosig-chrome-blood.zip`. Both versions expose `embed_post` to return the normalized post before the second, collection-level normalization. The preview uses the same model, input limits and scoring code.

Use `./extension/build.sh --trigrams` for an offline build without weights or reference tables.

To embed another compatible v3 checkpoint, run `./extension/build.sh /path/to/model.bin`. This replaces the output ZIP.

## Checks

Run `npm test` to compile and test the browser modules. For browser checks, build a ZIP first and install Python Playwright with Chromium. Set `CHROME` to a Chromium executable if needed.

```sh
node --test extension/tests/index.mjs  # compare indexed results with the built model
python3 extension/tests/interpret.py
python3 extension/tests/portability.py
python3 extension/tests/smoke.py
```

Tests run against fictional samples in temporary profiles. Fixture tests grant access to intercepted pages in a temporary manifest to emulate clicking the toolbar icon. Website markup can change. Review collected text before saving.

For the preview, set `NANOSIG_WASM=dist/blood.wasm` for the Node test and `NANOSIG_ZIP=dist/nanosig-chrome-blood.zip` for the Python tests.

[Privacy and permissions](PRIVACY.md)
