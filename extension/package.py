"""Package the locally built encoder and reviewed extension files."""

import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DIST = Path("../dist")
JS = DIST / "extension"
FILES = """manifest.json panel.html panel.css
icons/16.png icons/32.png icons/48.png icons/128.png""".split()
MODULES = """background panel errors collect files library limits score tiny
views/ui views/group views/results views/review
scoring/context scoring/evaluate scoring/interpret scoring/scoring-client
adapters/index adapters/hn adapters/linkedin adapters/reddit adapters/x""".split()


def package(mode):
    wasm = DIST / "tiny.wasm"
    if mode == "model" and wasm.stat().st_size >= 1_000_000:
        raise SystemExit("Encoder exceeds the sub-1 MB budget")
    with ZipFile(DIST / "nanosig-chrome.zip", "w", ZIP_DEFLATED) as output:
        output.write("../LICENSE", "LICENSE")
        for path in FILES:
            output.write(path)
        for module in MODULES:
            output.write(JS / f"{module}.js", f"{module}.js")
        if mode == "trigrams":
            output.write(JS / "trigram-engine.js", "engine.js")
            output.write(JS / "trigrams.js", "trigrams.js")
        else:
            output.write(JS / "engine.js", "engine.js")
            output.write(wasm, "tiny.wasm")
        # Reference percentiles depend on the checkpoint. Use regrouping for v3.
        output.writestr("backgrounds.js", "export const backgrounds = {sizes: [], tails: [], tables: {}}\n")


if __name__ == "__main__":
    package(sys.argv[1])
