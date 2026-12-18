"""Package the locally built encoder and reviewed extension files."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DIST = Path("../dist")
FILES = """manifest.json background.js panel.html panel.css panel.mjs
collect.mjs context.mjs files.mjs library.mjs score.mjs tiny.mjs
interpret.mjs adapters/index.mjs adapters/hn.mjs
adapters/linkedin.mjs adapters/reddit.mjs adapters/x.mjs
icons/16.png icons/32.png icons/48.png icons/128.png""".split()


def package(mode):
    wasm = DIST / "tiny.wasm"
    if mode == "model" and wasm.stat().st_size >= 1_000_000:
        raise SystemExit("Encoder exceeds the sub-1 MB budget")
    with ZipFile(DIST / "nanosig-chrome.zip", "w", ZIP_DEFLATED) as output:
        for path in FILES:
            output.write(path)
        if mode == "trigrams":
            output.write("trigram-engine.mjs", "engine.mjs")
            output.write("trigrams.mjs")
        else:
            output.write("engine.mjs")
            output.write(wasm, "tiny.wasm")
        # Reference percentiles depend on the checkpoint. Use regrouping for v3.
        output.writestr("backgrounds.mjs", "export const backgrounds = {}\n")


if __name__ == "__main__":
    package(sys.argv[1])
