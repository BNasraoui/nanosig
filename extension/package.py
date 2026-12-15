"""Package only reviewed files. Fetch the pinned Tiny assets at build time."""

import hashlib
import sys
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

DIST = Path("../dist")
RELEASE = "https://github.com/BNasraoui/nanosig/releases/download/v0.7.0/nanosig-chrome.zip"
HASHES = {
    "tiny.wasm": "ab1307d02209c610a6bc65a0646e7f22fc27f3b99380aa3b96332cb4670a0453",
    "backgrounds.mjs": "62bf5478010acaa185d066c5f0a31cc8a53c434f3bf543662687521838d3b764",
}
FILES = """manifest.json background.js panel.html panel.css panel.mjs
collect.mjs context.mjs files.mjs library.mjs score.mjs tiny.mjs
interpret.mjs adapters/index.mjs adapters/hn.mjs
adapters/linkedin.mjs adapters/reddit.mjs adapters/x.mjs
icons/16.png icons/32.png icons/48.png icons/128.png""".split()


def tiny_assets():
    cache = DIST / "tiny-0.7.0.zip"
    if not cache.exists():
        with urlopen(RELEASE, timeout=60) as response:
            cache.write_bytes(response.read())
    with ZipFile(cache) as archive:
        assets = {name: archive.read(name) for name in HASHES}
    for name, data in assets.items():
        if hashlib.sha256(data).hexdigest() != HASHES[name]:
            raise SystemExit(f"Unexpected {name} in {cache}. Remove the cached ZIP and rebuild.")
    return assets


def package(mode):
    assets = tiny_assets() if mode == "tiny" else {}
    with ZipFile(DIST / "nanosig-chrome.zip", "w", ZIP_DEFLATED) as output:
        for path in FILES:
            output.write(path)
        if mode == "trigrams":
            output.write("trigram-engine.mjs", "engine.mjs")
            output.write("trigrams.mjs")
        else:
            output.write("engine.mjs")
        if mode == "tiny":
            for name, data in assets.items():
                output.writestr(name, data)
        else:
            output.write("backgrounds.mjs")
            if mode == "custom":
                output.write(DIST / "tiny.wasm", "tiny.wasm")


if __name__ == "__main__":
    package(sys.argv[1])
