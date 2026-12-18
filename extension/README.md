# NanoSig for Chromium

Build a local library of writing samples, compare collections and see how much the result depends on the posts you choose. This is an experimental stylometry tool. Similar topics, stock phrases and changes in writing over time can all affect the result. It cannot establish who wrote a post.

## Install in Chrome or Brave

1. [Download NanoSig v0.8.0](https://github.com/BNasraoui/nanosig/releases/download/v0.8.0/nanosig-chrome.zip) and unzip it into a fresh folder. The model is included.
2. Open `chrome://extensions` or `brave://extensions` in browser version 116 or later and enable **Developer mode**.
3. Choose **Load unpacked** and select the folder containing `manifest.json`.

## Build from source

Use stable Rust, Python 3 and a POSIX shell. From the repository root, install the WebAssembly target once, then build offline. The build embeds `model.bin` in the extension.

```sh
rustup target add wasm32-unknown-unknown
./extension/build.sh
python3 -m zipfile -e dist/nanosig-chrome.zip dist/unpacked
```

Load `dist/unpacked` using steps 2 and 3 above. Reload the extension and reopen its panel after updates.

## Try it locally

1. Click the toolbar icon on an X profile, Reddit user comments page, LinkedIn activity page or Hacker News user threads page.
2. Scan loaded posts or start scrolling where supported. Review the selection and save it. You can also paste text, import one sample per line, or import NanoSig JSON and supported Discord or Telegram exports.
3. Highlight text and use the context menu to add it, compare it with one collection or rank your library. For a more useful comparison, save two collections and choose one as the source in Compare.

## What the result means

NanoSig runs in a local WebAssembly worker. It combines whole-post writing statistics and vocabulary with up to 16 windows of 160 UTF-8 bytes. For longer posts, the windows are spaced across the text. The v3 build uses random regrouping because reference percentiles are specific to the model that produced them.

The optional trigram build counts overlapping three-character sequences in up to 4,096 UTF-16 code units per post. It hashes them into 4,096 bins, takes square roots of relative frequencies and compares unit vectors with cosine similarity. The result is sensitive to vocabulary.

* **Two collections** use 10 or 50 posts per side, selected reproducibly after removing links, mentions, duplicate and shared text. The worker compares the observed similarity to 99 random regroupings of those same posts. A low score relative to the regroupings suggests differences. A failure to distinguish the collections is inconclusive.
* **Library ranking** uses up to 100 distinct samples from each collection. Exact copies can affect ranking. Open a pair for the shared-text check. Group comparisons remove shared text across all selected collections and count first places over repeated draws of ten samples. Draws can overlap.
* **One sample** compares its average similarity to other samples against the same measure for up to 100 saved examples, excluding an exact copy. It needs ten distinct references. This is a relative ranking within one collection.

## Other builds

Use `./extension/build.sh --trigrams` for an offline build without weights or reference tables.

To embed another compatible v3 checkpoint, run `./extension/build.sh /path/to/model.bin`. This replaces the output ZIP.

## Checks

Run `node --test extension/tests/*.test.mjs` with Node 22. For browser checks, build a ZIP first and install Python Playwright with Chromium. Set `CHROME` to a Chromium executable if needed.

```sh
python3 extension/tests/interpret.py
python3 extension/tests/portability.py
python3 extension/tests/smoke.py
```

Tests run against fictional samples in temporary profiles. Fixture tests grant access to intercepted pages in a temporary manifest to emulate clicking the toolbar icon. Website markup can change. Review collected text before saving.

[Privacy and permissions](PRIVACY.md)
