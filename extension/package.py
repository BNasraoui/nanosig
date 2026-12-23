"""Package the locally built encoder and reviewed extension files."""

import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

DIST = Path("../dist")
JS = DIST / "extension"
FILES = """panel.html panel.css
icons/16.png icons/32.png icons/48.png icons/128.png""".split()
MODULES = """background panel errors collect files library limits score tiny
views/ui views/group views/results views/review
scoring/context scoring/evaluate scoring/interpret scoring/scoring-client
scoring/post-index scoring/index-store
adapters/index adapters/hn adapters/linkedin adapters/reddit adapters/x""".split()


def package(mode):
    blood = mode == "blood"
    wasm = DIST / ("blood.wasm" if blood else "tiny.wasm")
    if mode != "trigrams" and wasm.stat().st_size >= 1_000_000:
        raise SystemExit("Encoder exceeds the sub-1 MB budget")
    name = "nanosig-chrome-blood.zip" if blood else "nanosig-chrome.zip"
    with ZipFile(DIST / name, "w", ZIP_DEFLATED) as output:
        output.write("../LICENSE", "LICENSE")
        if blood:
            manifest = json.loads(Path("manifest.json").read_text())
            manifest["name"] = "NanoSig (Blood preview)"
            output.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
            output.write("../blood/BLOOD-NOTICES.txt", "BLOOD-NOTICES.txt")
        else:
            output.write("manifest.json")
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
