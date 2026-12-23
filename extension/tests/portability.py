"""End-to-end file and profile test on the packaged extension with local HTML fixtures."""

import json
import os
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

sites = {
    "https://news.ycombinator.com/threads?id=river": (
        "HN / river",
        """<table><tr class="athing comtr" id="901">
<td><span class="comhead"><a href="user?id=river">river</a></span>
<div class="commtext">Original text<p>&gt; a quote</p></div></td></tr>
<tr class="comtr" id="902"><td><span class="comhead"><a class="hnuser" href="user?id=other">other</a></span>
<div class="commtext">wrong author</div></td></tr></table>""",
    ),
    "https://www.reddit.com/user/river/comments/": (
        "Reddit / u/river",
        """<shreddit-comment author="river" thingid="t1_abcd"><div slot="comment">
<blockquote>quoted</blockquote><p>Original text</p></div></shreddit-comment>
<shreddit-comment author="wrong" thingid="t1_abc"><div slot="comment">Other user</div></shreddit-comment>""",
    ),
    "https://old.reddit.com/user/river/comments/": (
        "Reddit / u/river",
        """<div class="thing comment" data-author="river" data-fullname="t1_123">
<div class="entry"><div class="usertext-body"><div class="md"><p>Original text</p><pre>code</pre></div></div></div></div>""",
    ),
    "https://www.linkedin.com/in/river/recent-activity/all/": (
        "LinkedIn / river",
        """<div data-urn="urn:li:activity:101">
<div class="update-components-actor"><a href="/in/river/">river</a></div><div class="update-components-text">Original text</div></div>
<div data-urn="urn:li:activity:102"><div class="update-components-actor"><a href="/in/other/">other</a></div><div class="update-components-text">Other user</div></div>""",
    ),
}
with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    folder = Path(tmp) / "extension"
    with zipfile.ZipFile(
        os.getenv("NANOSIG_ZIP", Path(__file__).resolve().parents[2] / "dist/nanosig-chrome.zip")
    ) as z:
        assert not any(
            Path(name).name in {"audit.js", "controls.js"}
            or name.startswith("tests/")
            for name in z.namelist()
        )
        z.extractall(folder)
    manifest = folder / "manifest.json"
    spec = json.loads(manifest.read_text())
    assert "host_permissions" not in spec
    spec["host_permissions"] = ["/".join(url.split("/")[:3]) + "/*" for url in sites]
    manifest.write_text(json.dumps(spec))
    ctx = pw.chromium.launch_persistent_context(
        str(Path(tmp) / "profile"),
        executable_path=os.getenv("CHROME"),
        headless=True,
        args=[f"--disable-extensions-except={folder}", f"--load-extension={folder}"],
    )
    sw = (
        ctx.service_workers[0]
        if ctx.service_workers
        else ctx.wait_for_event("serviceworker")
    )
    tab = ctx.pages[0]
    ctx.route(
        "https://**/*",
        lambda r: (
            r.fulfill(content_type="text/html", body=sites[r.request.url][1])
            if r.request.url in sites
            else r.abort()
        ),
    )
    panel = ctx.new_page()
    panel.set_viewport_size({"width": 360, "height": 740})
    panel.set_default_timeout(4000)
    errors = []
    panel.on("pageerror", lambda err: errors.append(str(err)))
    panel.add_init_script("""if(location.protocol==='chrome-extension:'){
      const find=chrome.tabs.query.bind(chrome.tabs)
      chrome.tabs.query=()=>find({url:'https://*/*'})
    }""")

    def click(text):
        panel.get_by_role("button", name=text, exact=True).click()

    for url, (name, _) in sites.items():
        tab.goto(url)
        panel.goto(sw.url.replace("background.js", "panel.html"))
        expect(panel.locator("h1")).to_have_text(name)
        click("Scan page ↓")
        expect(panel.locator("label")).to_have_count(1)
        expect(panel.locator("label")).to_have_text("Original text")
        click("← Back")
    if os.getenv("HN_FIXTURE"):
        from urllib.parse import parse_qs, urlparse

        url = os.environ["HN_URL"]
        user = parse_qs(urlparse(url).query)["id"][0]
        sites[url] = ("HN / " + user, Path(os.environ["HN_FIXTURE"]).read_text())
        tab.goto(url)
        panel.reload()
        expect(panel.locator("h1")).to_have_text("HN / " + user)
        click("Scan page ↓")
        expect(panel.locator("label").first).to_be_visible()
        print(
            "Real HN snapshot, matching comments",
            panel.locator("label").count(),
            flush=True,
        )
        click("← Back")
    for name, prefix in [
        ("Questions", "why??? what?! "),
        ("Minutes", "The meeting was held in room "),
    ]:
        with panel.expect_file_chooser() as fc:
            click("Import file")
        fc.value.set_files(
            {
                "name": name + ".txt",
                "mimeType": "text/plain",
                "buffer": "\n".join(prefix + str(i) for i in range(23)).encode(),
            }
        )
        click("Save 23 samples")
    model = (folder / "tiny.wasm").exists()

    def check_index(expected, removed=None):
        panel.evaluate("""async ([expected,removed]) => {
          const {readIndexes} = await import('./scoring/index-store.js')
          const {encoder} = await import('./engine.js')
          const {version} = await encoder()
          const {library} = await chrome.storage.local.get('library')
          const ids = library.map(c => c.id)
          const keys = removed ? [...ids, removed] : ids
          const deadline = performance.now() + 4000
          do {
            const saved = await readIndexes(keys, version, true)
            if (saved.size === ids.length && ids.every((id,i) =>
                saved.get(id)?.posts.length === expected[i])) {
              if (expected[0] === 22 && saved.get(ids[0]).texts.includes('why??? what?! 0'))
                throw Error('Removed text was indexed')
              if ((await readIndexes(ids, 'wrong-model', true)).size)
                throw Error('Reused embeddings from a different model')
              return
            }
            await new Promise(resolve => setTimeout(resolve, 50))
          } while (performance.now() < deadline)
          throw Error('Index out of sync')
        }""", [expected, removed])

    if model:
        # The panel can close immediately after saving. The background worker
        # owns indexing and must make both corpora available to a new panel.
        expect(panel.locator(".row")).to_have_count(2)
        panel.reload()
        check_index([23, 23])
    workers = []
    panel.on("worker", workers.append)
    panel.locator(".row").first.click()
    with panel.expect_download() as result:
        click("Export JSON")
    assert len(json.loads(Path(result.value.path()).read_text())["samples"]) == 23
    click("Match library")
    expect(panel.locator(".pair-heading")).to_contain_text("23 samples")
    expect(panel.locator(".takeaway")).to_be_visible()
    expect(panel.locator(".comparison-count")).to_have_count(0)
    panel.screenshot(path="/tmp/nanosig-contrast.png", full_page=True)
    click("NanoSig home")
    panel.locator("textarea").fill("Want to go for lunch?")
    click("Compare")
    panel.locator(".row").first.click()
    expect(panel.locator(".evidence")).to_contain_text("of 23")
    assert len(workers) == 1, "Successful comparisons should reuse the idle scoring worker"
    # Replace an in-flight comparison. Its reply must not reach the new job.
    assert panel.evaluate("""async () => {
      const {runScore} = await import('./scoring/scoring-client.js')
      const {library} = await chrome.storage.local.get('library')
      return new Promise((resolve, reject) => {
        runScore({kind:'ranking', query:['first'], library}, () => reject('stale reply'), reject)
        runScore({kind:'typicality', query:['second'], library:[library[0]]},
          result => resolve(result.kind), reject)
      })
    }""") == "typicality"
    assert len(workers) == 2
    click("NanoSig home")
    for name, prefix in [
        ("Garden", "The blue pot by the gate "),
        ("Letters", "Dear reader, my desk is covered in notes. "),
        ("Logs", "Service reloaded. Status "),
    ]:
        with panel.expect_file_chooser() as fc:
            click("Import file")
        fc.value.set_files(
            {
                "name": name + ".txt",
                "mimeType": "text/plain",
                "buffer": "\n".join(prefix + str(i) for i in range(12)).encode(),
            }
        )
        click("Save 12 samples")
    click("Compare")
    panel.get_by_label("Compare from").select_option(label="Questions")
    panel.locator(".row").filter(has_text="Minutes").click()
    expect(panel.locator(".pair-result")).to_be_visible()
    expect(panel.locator("details, meter, table")).to_have_count(0)
    click("Compare with others")
    expect(panel.locator(".standing")).to_have_count(4)
    expect(panel.locator(".context")).to_contain_text("of 20 rounds")
    assert panel.evaluate("document.documentElement.scrollWidth <= innerWidth")
    panel.screenshot(path="/tmp/nanosig-context.png", full_page=True)
    panel.get_by_text("Choose comparison group").click()
    panel.get_by_role("checkbox").first.uncheck()
    click("Update comparison")
    expect(panel.locator(".standing")).to_have_count(3)
    panel.locator(".back").first.click()
    expect(panel.locator(".pair-result")).to_be_visible()
    click("NanoSig home")
    expect(panel.locator(".row")).to_have_count(5)
    for title in ("Check a match", "Test library"):
        expect(panel.get_by_role("button", name=title, exact=True)).to_have_count(0)
    panel.screenshot(path="/tmp/nanosig-library.png", full_page=True)
    if model:
        panel.on("dialog", lambda dialog: dialog.accept())
        panel.locator(".row").first.click()
        panel.get_by_role("button", name="Remove", exact=True).first.click()
        expect(panel.locator("article")).to_have_count(22)
        check_index([22, 23, 12, 12, 12])
        removed = panel.evaluate("async () => (await chrome.storage.local.get('library')).library[0].id")
        click("Delete corpus")
        expect(panel.locator(".row")).to_have_count(4)
        check_index([23, 12, 12, 12], removed)
    assert not errors, errors
    ctx.close()
    print(
        "Profile fixtures, import/export, library and group comparisons, corpus comparison and individual text passed."
    )
