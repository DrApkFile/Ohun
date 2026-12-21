"""Screenshot the built judge page at desktop and phone widths (390 px), so
the cover image and the small-screen check come from the real page."""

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
        browser.close()
finally:
    server.terminate()
