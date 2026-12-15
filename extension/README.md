# NanoSig for Chromium

Build a local library of writing samples, compare collections and see how much the result depends on the posts you choose. This is an experimental stylometry tool. Similar topics, stock phrases and changes in writing over time can all affect the result. It cannot establish who wrote a post.

## Try it locally

[Download Tiny](https://github.com/BNasraoui/nanosig/releases/download/v0.7.0/nanosig-chrome.zip) and unzip it into a fresh folder. [Character trigrams](https://github.com/BNasraoui/nanosig/releases/download/v0.7.0/nanosig-trigrams.zip) are available as an alternative.

To package from source instead, use Python 3 and a POSIX shell from the repository root. The first build downloads the release ZIP into `dist/tiny-0.7.0.zip`. You can also put the downloaded ZIP there yourself for an offline build. The packager verifies the SHA-256 hashes of the two assets it uses. The installed extension never downloads a model.

```sh
./extension/build.sh
python3 -m zipfile -e dist/nanosig-chrome.zip dist/unpacked
```

In Chrome or Brave 116 or later, open the extensions manager, enable developer mode and load the unpacked directory. Use a fresh directory when switching builds. Reload the extension and reopen its panel after updates.

1. Click the toolbar icon on an X profile, Reddit user comments page, LinkedIn activity page or Hacker News user threads page.
2. Scan loaded posts or start scrolling where supported. Review the selection and save it. You can also paste text, import one sample per line, or import NanoSig JSON and supported Discord or Telegram exports.
3. Highlight text and use the context menu to add it, compare it with one collection or rank your library. For a more useful comparison, save two collections and choose one as the source in Compare.

## What the result means

The default Tiny build encodes collections with a Rust neural network running in a local WebAssembly worker. Long posts contribute their first and last 80 bytes. For supported pairs the percentage shows how frequently different accounts in a historical sample scored at least that high. It does not give the probability that two accounts share a writer.

Reference samples cover historical data science Twitter at 10 posts and three Reddit communities at 10 and 50 posts. The 50-post Twitter sample was too small. The reference sets have a different mix of topics and dates from many live pages. The rare-overlap label uses a reference tail below 1%. Observed false alarms on held-out 50-post Reddit pairs reached 13 in 648 (2.0%). Treat the label as exploratory.

The optional trigram build counts overlapping three-character sequences in up to 4,096 UTF-16 code units per post. It hashes them into 4,096 bins, takes square roots of relative frequencies and compares unit vectors with cosine similarity. The result is sensitive to vocabulary.

* **Two collections** use 10 or 50 posts per side, selected reproducibly after removing links, mentions, duplicate and shared text. Without a matching reference table, compare the observed similarity to 99 random regroupings of those same posts. A low score relative to the regroupings suggests differences. A failure to distinguish the collections is inconclusive.
* **Library ranking** uses up to 100 distinct samples from each collection. Exact copies can affect ranking. Open a pair for the shared-text check. Group comparisons remove shared text across all selected collections and count first places over repeated draws of ten samples. Draws can overlap.
* **One sample** compares its average similarity to other samples against the same measure for up to 100 saved examples, excluding an exact copy. It needs ten distinct references. This is a relative ranking within one collection.

## Other builds

Use `./extension/build.sh --trigrams` for an offline build without weights or reference tables.

## Custom Tiny checkpoint

To compile Tiny into the extension with a compatible, trusted packed checkpoint, run

```sh
rustup target add wasm32-unknown-unknown
./extension/build.sh /path/to/tiny.bin
```

This replaces the output ZIP. The compiled WebAssembly module includes your weights. Custom builds omit the reference tables because calibration depends on the checkpoint. The build works offline once the Rust target is installed. Both builds show the active method on the results screen. Neither infers a probability of common authorship.

## Checks

Run `node --test extension/tests/*.test.mjs` with Node 22. For browser checks, build a ZIP first and install Python Playwright with Chromium. Set `CHROME` to a Chromium executable if needed.

```sh
python3 extension/tests/interpret.py
python3 extension/tests/portability.py
python3 extension/tests/smoke.py
```

Tests run against fictional samples in temporary profiles. Fixture tests grant access to intercepted pages in a temporary manifest to emulate clicking the toolbar icon. Website markup can change. Review collected text before saving.

[Privacy and permissions](PRIVACY.md)
