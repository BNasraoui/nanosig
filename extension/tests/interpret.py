"""Packaged UI regression. Only fictional posts in a disposable extension profile."""

import os
import re
import tempfile
import zipfile
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

evening = [
    "anyone else up for the meteor shower tonight?",
    "finally got the tripod to stop wobbling. small victories!",
    "clouds again... naturally.",
    "i could watch saturn all night",
    "that little red light on the camera is absurdly bright",
    "is it even a camping trip if you remember all the cables?",
    "the moon looks unreal right now!",
    "two hours in the cold and one good frame. worth it.",
    "any tips for keeping dew off the lens?",
    "that was the brightest fireball i’ve ever seen",
    "first clear night in weeks and i’m working late. classic.",
    "ok, who ordered the fog?",
    "no filters, just a very patient friend holding the shutter",
    "the stars are out. see you in the morning!",
    "still fighting with the focus ring",
    "coffee, gloves, spare batteries. what am i missing?",
    "did the sky just turn green?",
    "turns out the best spot was the backyard all along",
    "found a new favourite hill just outside town",
    "one more photo before bed. probably.",
]
morning = [
    "anyone else waiting for the clouds to clear?",
    "finally fixed that tripod. took long enough!",
    "rain again... of course.",
    "i could watch the waves all day",
    "the little light on my charger kept me up all night",
    "is it a proper hike if you don’t forget the snacks?",
    "the sunrise looks unreal this morning!",
    "three hours on the trail for one good photo. worth it.",
    "any tips for getting sand out of the camera?",
    "that was the biggest wave i’ve ever seen",
    "first sunny morning in ages and i’m stuck inside. classic.",
    "ok, who brought the wind?",
    "no tripod, just a very steady hand",
    "the sun is up. see you out there!",
    "still fighting with the alarm clock",
    "coffee, boots, dry socks. what else do i need?",
    "did the water just turn pink?",
    "turns out the best view was from the car park",
    "found a new favourite beach just south of town",
    "one more swim before breakfast. probably.",
]


def corpus(name, rows):
    return dict(
        id=name,
        name=name,
        samples=[
            dict(id=f"{name}{i}", source=f"x/{name}/{i}", text=t)
            for i, t in enumerate(rows)
        ],
    )


with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
    folder = Path(tmp) / "extension"
    with zipfile.ZipFile(
        os.getenv("NANOSIG_ZIP", Path(__file__).resolve().parents[2] / "dist/nanosig-chrome.zip")
    ) as z:
        z.extractall(folder)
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
    panel = ctx.pages[0]
    panel.set_default_timeout(7500)
    panel.set_viewport_size({"width": 340, "height": 600})
    panel.goto(sw.url.replace("background.js", "panel.html"))
    errors = []
    panel.on("pageerror", lambda err: errors.append(str(err)))

    def compare(right, repeated=False):
        saved = [corpus("Demo · Night", evening), corpus("Demo · Dawn", right)]
        panel.evaluate("(library)=>chrome.storage.local.set({library})", saved)
        panel.reload()
        panel.get_by_role("button", name="Compare", exact=True).click()
        panel.get_by_label("Compare from").select_option(label="Demo · Night")
        panel.locator(".row").first.click()
        expect(panel.locator(".takeaway")).to_be_visible()
        if (
            not repeated and "tiny.wasm" in z.namelist()
            and (folder / "backgrounds.js").stat().st_size > 500
        ):
            expect(panel.locator(".comparison-count strong")).to_have_text(
                re.compile(r"^(Under |[\d.]+–)[\d.]+%$")
            )
        else:
            expect(panel.locator(".comparison-count")).to_have_count(0)
        expect(panel.locator("details, meter, table")).to_have_count(0)
        assert len(panel.locator("main").inner_text().split()) <= 65
        assert panel.evaluate("document.documentElement.scrollHeight <= innerHeight")
        assert panel.evaluate("document.documentElement.scrollWidth <= innerWidth")
        print(panel.locator(".takeaway").inner_text(), flush=True)

    compare(morning)
    panel.screenshot(path="/tmp/nanosig-explained.png", full_page=True)
    compare(
        [
            f"The regional observatory released its quarterly forecast for sector {i}. See the full report for details."
            for i in range(20)
        ]
        + [evening[0]], repeated=True
    )
    expect(panel.locator(".takeaway")).to_contain_text("1 shared post")
    panel.screenshot(path="/tmp/nanosig-ordinary.png", full_page=True)
    assert not errors, errors
    ctx.close()
