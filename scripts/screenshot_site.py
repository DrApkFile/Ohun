"""Screenshot the built judge page at desktop and phone widths (390 px), so
the cover image and the small-screen check come from the real page."""

import json
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

site = sys.argv[1] if len(sys.argv) > 1 else "site"
server = subprocess.Popen([sys.executable, "-m", "http.server", "8765", "-d", site],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(1.5)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for name, width in (("cover.png", 1280), ("phone.png", 390)):
            page = browser.new_page(viewport={"width": width, "height": 900})
            page.goto("http://127.0.0.1:8765/index.html")
            page.wait_for_selector(".clip")
            page.wait_for_timeout(500)
            page.screenshot(path=f"{site}/{name}", full_page=False)
            page.screenshot(path=f"{site}/{name.replace('.png', '-full.png')}", full_page=True)
            overflow = page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
            print(name, "horizontal overflow:", overflow)
            if overflow and width == 390:
                raise SystemExit("page overflows at 390 px")
        # The try-it box end to end, with a stand-in for Groq (CI has no key):
        # a sample loads, Transcribe scores the stock answer in the browser,
        # and the tuned card says when its server runs.
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.route("**/api/stock", lambda route: route.fulfill(
            status=200, content_type="application/json",
            body=json.dumps({"model": "whisper-large-v3", "text": "Ṣé mo ní àgbàlá òjò? I no know", "seconds": 0.9})))
        page.goto("http://127.0.0.1:8765/index.html")
        if page.evaluate("(async () => (await (await fetch('data.json')).json()).try)()"):
            page.wait_for_selector("#samples button")
            page.click("#samples button")
            page.wait_for_function("!document.querySelector('#go').disabled")
            page.click("#go")
            page.wait_for_function("document.querySelector('#try-status').textContent.startsWith('Done')", timeout=20000)
            cards = page.locator("#try-out .ans").all_inner_texts()
            print("try-it:", page.inner_text("#try-status"), "|", [c.split("\n")[0:2] for c in cards])
            if len(cards) != 2 or "of Yoruba words right" not in cards[0]:
                raise SystemExit("try-it box did not score the stock answer")
            page.locator("#try").screenshot(path=f"{site}/try-it.png")
        if errors:
            raise SystemExit(f"page errors: {errors}")
        browser.close()
finally:
    server.terminate()
