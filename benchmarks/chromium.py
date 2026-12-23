"""Benchmark comparisons from three packaged extensions in temporary profiles."""

import argparse
import hashlib
import json
import os
import statistics
import tempfile
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import sync_playwright

DIST = Path(__file__).resolve().parents[1] / "dist"
BASELINE = "52e7562fa4828b26b1d1f7a1a045800993f0ff23fc6bcf6eae99b9cc8a108aa6"


def corpus(key, texts):
    return {
        "id": key,
        "name": key,
        "samples": [{"text": t, "id": str(i)} for i, t in enumerate(texts)],
    }


def setup(pw, directory, path, posts, indexed):
    root = directory / "extension"
    with ZipFile(path) as z:
        z.extractall(root)
    ctx = pw.chromium.launch_persistent_context(
        str(directory / "profile"),
        executable_path=os.getenv("CHROME"),
        headless=True,
        args=[f"--disable-extensions-except={root}", f"--load-extension={root}"],
    )
    sw = (
        ctx.service_workers[0]
        if ctx.service_workers
        else ctx.wait_for_event("serviceworker")
    )
    panel = ctx.pages[0]
    panel.goto(sw.url.replace("background.js", "panel.html"))
    library = [
        corpus(
            "A", [f"OK!!! tbh omg why is it raining AGAIN?! {i}" for i in range(20)]
        ),
        corpus(
            "B",
            [
                f"Accordingly, the committee has adjourned until the next session. {i}"
                for i in range(20)
            ],
        ),
        corpus("big", posts[:2000]),
        corpus("small", posts[:100]),
    ]
    panel.evaluate(
        """async ([library, queries, indexed]) => {
      const [a,b,big,small] = library
      await chrome.storage.local.set({library})
      const {encoder} = await import('./engine.js')
      const model = await encoder()
      let buildIndex
      if (indexed) {
        const {readIndexes} = await import('./scoring/index-store.js')
        buildIndex = (await import('./scoring/post-index.js')).buildIndex
        const ids = library.map(c => c.id)
        const deadline = performance.now() + 15000
        while ((await readIndexes(ids, model.version, true)).size !== ids.length) {
          if (performance.now() > deadline) throw Error('No index')
          await new Promise(resolve => setTimeout(resolve, 50))
        }
      }
      const {runScore} = await import('./scoring/scoring-client.js')
      const {prepare} = await import('./scoring/context.js')
      const texts = prepare(big.samples.map(s => s.text))
      window.measure = async ([job, round]) => {
        if (job === 'index') {
          const start = performance.now()
          const {vector} = buildIndex(texts, model.post)
          return [performance.now() - start, [...vector]]
        }
        const query = [queries[round]]
        const request = {
          small: {kind:'typicality', query, library:[small]},
          big: {kind:'typicality', query, library:[big]},
          ranking: {kind:'ranking', query, library:[small,big]},
          pair: {kind:'pair', site:null, sourceId:a.id, query:a.samples.map(t => t.text), library:[b]}
        }[job]
        const start = performance.now()
        const result = await new Promise((ok,fail) => runScore(request,ok,fail))
        return [performance.now() - start, result]
      }
    }""",
        [library, posts[2000:2009], indexed],
    )
    return panel


def benchmark(panels, job):
    names = list(panels)[1:] if job == "index" else list(panels)
    times = {name: [] for name in names}
    for r in range(9):
        results = {}
        for j in range(len(names)):
            name = names[(r + j) % len(names)]
            ms, results[name] = panels[name].evaluate(
                "args => window.measure(args)", [job, r]
            )
            if r >= 2:
                times[name].append(ms)
        if job == "index":
            assert (
                max(
                    abs(x - y)
                    for x, y in zip(results["rust"], results["blood"], strict=True)
                )
                < 1e-5
            )
        elif job == "ranking":
            assert results["baseline"] == results["rust"]
            a, b = results["baseline"]["scores"], results["blood"]["scores"]
            assert max(abs(x - y) for x, y in zip(a, b, strict=True)) < 1e-5
            assert sorted(range(len(a)), key=a.__getitem__) == sorted(
                range(len(b)), key=b.__getitem__
            )
        else:
            assert results["baseline"] == results["rust"] == results["blood"]
    print(
        job, {k: round(statistics.median(v), 3) for k, v in times.items()}, flush=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--posts", type=Path, help="JSON array of at least 2,009 posts")
    args = parser.parse_args()
    assert hashlib.sha256(args.baseline.read_bytes()).hexdigest() == BASELINE
    if args.posts:
        posts = json.loads(args.posts.read_text())
    else:
        line = "Quick, is this working? They're probably walking home now. "
        posts = [f"{i} " + (line * 5)[: 30 + i * 73 % 220] for i in range(2009)]
    assert len(posts) >= 2009 and all(isinstance(p, str) for p in posts)
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        packages = {
            "baseline": args.baseline,
            "rust": DIST / "nanosig-chrome.zip",
            "blood": DIST / "nanosig-chrome-blood.zip",
        }
        panels = {
            k: setup(pw, Path(tmp) / k, path, posts, k != "baseline")
            for k, path in packages.items()
        }
        print(panels["rust"].evaluate("navigator.userAgent"))
        for job in ["index", "small", "big", "ranking", "pair"]:
            benchmark(panels, job)
        for panel in panels.values():
            panel.context.close()


if __name__ == "__main__":
    main()
