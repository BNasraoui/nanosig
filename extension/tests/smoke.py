"""Run with uv run --with playwright python extension/tests/smoke.py"""

import json
import os
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def tweet(author, number, text, extra=""):
    return f"""<article data-testid="tweet"><a role="link" href="/{author}/status/{number}"><time></time></a>
        <div data-testid="tweetText">{text}</div>{extra}</article>"""


sample = "Look at the clouds! How far will that rain go?"
quote_only = tweet(
    "river",
    5,
    "",
    '<div role="link"><div data-testid="tweetText">quoted only</div></div>',
)
html = (
    "<main>"
    + quote_only
    + tweet(
        "river",
        1,
        sample,
        '<div role="link"><div data-testid="tweetText">quoted</div></div>',
    )
    * 2
)
html += tweet("someone", 2, "another person") + tweet(
    "river", 3, "Second post<br>New line"
)
html += (
    tweet("river", 4, "partial", '<a data-testid="tweet-text-show-more-link">More</a>')
    + "</main>"
)

with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    root = Path(tmp) / "extension"
    with zipfile.ZipFile(
        os.getenv("NANOSIG_ZIP", Path(__file__).resolve().parents[2] / "dist/nanosig-chrome.zip")
    ) as z:
        z.extractall(root)
    # Test-only origin grant substitutes for a physical activeTab toolbar click.
    manifest = root / "manifest.json"
    spec = json.loads(manifest.read_text())
    assert "host_permissions" not in spec
    assert "'unsafe-inline'" not in spec["content_security_policy"]["extension_pages"]
    spec["host_permissions"] = ["https://x.com/*"]
    manifest.write_text(json.dumps(spec))
    ctx = pw.chromium.launch_persistent_context(
        str(Path(tmp) / "profile"),
        executable_path=os.getenv("CHROME"),
        headless=True,
        args=[f"--disable-extensions-except={root}", f"--load-extension={root}"],
    )
    sw = (
        ctx.service_workers[0]
        if ctx.service_workers
        else ctx.wait_for_event("serviceworker")
    )
    site = ctx.pages[0]
    ctx.route(
        "https://x.com/**",
        lambda route: route.fulfill(content_type="text/html", body=html),
    )
    site.goto("https://x.com/river")
    panel = ctx.new_page()
    panel.set_viewport_size({"width": 380, "height": 760})
    panel.on("pageerror", lambda e: print("ERROR", e))
    panel.on("console", lambda m: print(m.text) if m.type == "error" else None)
    # Standalone panel tab targets the fixture tab even while the panel has focus.
    panel.add_init_script("""if (location.protocol === 'chrome-extension:') {
      const tabs = chrome.tabs.query.bind(chrome.tabs)
      chrome.tabs.query = () => tabs({url:'https://x.com/*'})
    }""")
    panel.goto(sw.url.replace("background.js", "panel.html"))
    panel.set_default_timeout(3500)
    expect(panel.locator("textarea")).to_have_js_property("spellcheck", False)
    panel.locator("textarea").fill("a" * 32769)
    panel.get_by_role("button", name="Match", exact=True).click()
    expect(panel.locator("body > [role=status]")).to_contain_text("32,768")
    panel.locator("textarea").fill("")
    # An open panel from before corpus comparisons sends a single text field.
    results = panel.evaluate("""async () => {
      const worker = new Worker('./score.js', {type:'module'})
      const send = data => new Promise((resolve, reject) => {
        worker.onmessage = event => resolve(event.data.error || event.data)
        worker.onerror = reject
        worker.postMessage(data)
      })
      const library = [{name:'Reference',samples:[{text:'Look at the sky!'}]}]
      const text = 'Look at those clouds! ☁️'
      const legacy = await send({library, text})
      const current = await send({library, query:[text]})
      const pair = await send({kind:'pair', library, query:[text], site:null})
      const invalid = await send({library:[{name:'Broken', samples:[]}], query:[text]})
      const oversized = await send({library, text:'a'.repeat(32769)})
      const many = await send({library, query:Array(10000).fill('a')})
      worker.terminate()
      return {legacy, current, invalid, oversized, many, pair}
    }""")
    assert results["legacy"] == results["current"], results
    assert results["current"] == {"typicality": None}
    assert results["pair"] == {"kind": "insufficient", "info": {"counts": [1, 1]}}
    assert "Broken" in results["invalid"]
    assert "32,768" in results["oversized"]
    assert "10,000" in results["many"]

    def click(name):
        panel.get_by_role("button", name=name, exact=True).click()

    def menu(action, text):
        panel.evaluate(
            """async ([action,text])=>chrome.storage.session.set({
        ['request-'+(await chrome.windows.getCurrent()).id]:{action,text,id:crypto.randomUUID(),time:Date.now()}})""",
            [action, text],
        )

    expect(panel.locator("h1")).to_have_text("@river")
    auto = panel.get_by_role("button", name="Auto-collect")
    scan = panel.get_by_role("button", name="Scan page")
    expect(auto).to_have_css("color", "rgb(224, 222, 244)")
    expect(auto).to_have_css("background-color", "rgb(12, 11, 16)")
    expect(scan).to_have_css("color", "rgb(12, 11, 16)")
    expect(scan).to_have_css("background-color", "rgb(235, 188, 186)")
    auto.hover()
    expect(auto).to_have_css("color", "rgb(235, 188, 186)")
    scan.hover()
    expect(scan).to_have_css("background-color", "rgb(243, 211, 209)")
    panel.mouse.move(0, 0)
    panel.screenshot(path="/tmp/nanosig-home.png")
    click("Compare")
    expect(
        panel.get_by_text("Save a reference corpus before comparing samples.")
    ).to_be_visible()
    click("Collect or add samples")
    site.set_content(
        "<main>"
        + tweet("someone", 9, "other")
        + tweet(
            "river", 8, "short", '<a data-testid="tweet-text-show-more-link">More</a>'
        )
        + "</main>"
    )
    click("Scan page ↓")
    expect(panel.locator("main [role=status]")).to_contain_text(
        "1 by other accounts, 1 truncated"
    )
    site.set_content("<main>" + tweet("river", 8, "a" * 32769) + "</main>")
    click("Scan page ↓")
    expect(panel.locator("body > [role=status]")).to_contain_text("32,768")
    expect(panel.locator("label")).to_have_count(0)
    site.set_content(html)
    click("Scan page ↓")
    expect(panel.locator("label")).to_have_count(2)
    expect(panel.locator("label").first).to_have_text(sample)
    expect(panel.locator("label").last).to_have_text("Second post\nNew line")
    click("Save 2 samples")
    click("Scan page ↓")
    expect(panel.locator("label")).to_have_count(0)
    click("← Back")
    menu(
        "add",
        "An analysis of the city’s finances reveals higher expenditures this year.",
    )
    panel.get_by_placeholder("Corpus name").fill("Editorial")
    click("Save 1 sample")
    expect(panel.locator(".row")).to_have_count(2)
    click("Compare")
    expect(panel.locator("h1")).to_have_text("Compare with")
    expect(panel.locator("textarea")).to_have_js_property("spellcheck", False)
    site.locator('[data-testid="tweetText"]').filter(has_text=sample).first.evaluate(
        "node => window.getSelection().selectAllChildren(node)"
    )
    click("Use page selection")
    expect(panel.locator("textarea")).to_have_value(sample)
    panel.get_by_label("Compare from").select_option(label="@river")
    expect(panel.locator(".row")).to_have_count(1)
    panel.locator(".row").click()
    expect(panel.get_by_text("Not enough writing yet")).to_be_visible()
    expect(panel.locator("blockquote")).to_contain_text("@river")
    click("NanoSig home")
    panel.locator("textarea").fill(sample)
    click("Compare")
    panel.locator(".row").first.click()
    expect(panel.locator(".warn").first).to_contain_text("Exact sample")
    click("NanoSig home")
    panel.locator("textarea").fill("Oh, look at the rain! Where did that come from?")
    click("Match")
    expect(panel.locator(".row")).to_have_count(2)
    panel.locator(".row").first.click()
    expect(panel.get_by_text("Too little writing", exact=False)).to_be_visible()
    panel.screenshot(path="/tmp/nanosig-score.png")
    menu("compare", sample)
    panel.locator(".row").first.click()
    expect(panel.locator(".warn").first).to_contain_text("Exact sample")
    expect(panel.locator("small")).to_have_text("REFERENCE  /  2 SAMPLES")
    expect(panel.locator("meter, details")).to_have_count(0)
    click("NanoSig home")
    panel.locator(".row").last.click()
    panel.on("dialog", lambda dialog: dialog.accept())
    click("Delete corpus")
    expect(panel.locator(".row")).to_have_count(1)
    # Simulate a timeline that replaces ten cards on scroll, overlapping two.
    batches = [
        "".join(tweet("river", i, f"Post {i}") for i in range(start, start + 10))
        for start in (1, 9, 17, 25, 33, 41, 49)
    ]
    site.set_content('<main style="height:20000px"></main>')
    site.evaluate(
        """batches => {
      let index = 0
      const main = document.querySelector('main')
      main.innerHTML = batches[index]
      window.onscroll = () => main.innerHTML = batches[++index] || ''
    }""",
        batches,
    )
    site.bring_to_front()
    click("Auto-collect")
    click("Start scrolling")
    expect(panel.locator("label")).to_have_count(50, timeout=12000)
    expect(panel.locator("label").first).to_have_text("Post 2")
    expect(panel.locator("label").last).to_have_text("Post 52")
    click("Save 50 samples")
    expect(panel.locator(".row")).to_contain_text("52 samples")
    site.evaluate("""() => { window.onscroll = null }""")
    site.set_content("<main>" + tweet("river", 100, "Stop early") + "</main>")
    click("Auto-collect")
    click("Start scrolling")
    expect(panel.locator("progress")).to_have_attribute("value", "1")
    click("Stop and review")
    expect(panel.locator("label")).to_have_count(1)
    click("← Back")
    expect(panel.locator(".row")).to_contain_text("52 samples")
    click("Auto-collect")
    click("Start scrolling")
    expect(panel.locator("progress")).to_have_attribute("value", "1")
    site.evaluate("history.pushState({}, '', '/another')")
    expect(panel.get_by_text("Active profile changed.")).to_be_visible()
    expect(panel.locator("label")).to_have_count(1)
    ctx.close()
    print("Extension smoke test passed")
