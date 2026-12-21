"""Record the demo's picture frame by frame from the real page and the scene
pages, following demo/timeline.json, then encode a silent video.

  python demo/record.py [live_url]   -> demo/build/picture.mp4
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

FPS = 24
W, H, SCALE = 1280, 720, 1.5
SITE_SCENES = {"hook", "idea", "listen", "mechanism", "guards", "result", "ci"}

SITE_JS = r"""
window.demoInit = () => {
  document.documentElement.style.scrollBehavior = 'auto';
  const st = document.createElement('style');
  st.textContent = `body{font-family:Inter,ui-sans-serif,system-ui,sans-serif!important}
    .hl{box-shadow:0 0 0 3px #ff7a45, 0 18px 40px rgba(255,122,69,.18)!important;transition:none}`;
  document.head.appendChild(st);
};
window.topOf = (sel, off) => {
  const el = document.querySelector(sel);
  return el.getBoundingClientRect().top + scrollY + (off || 0);
};
window.mark = (els, on) => els.forEach((e, i) => e && e.classList.toggle('hl', !!on[i]));
true;
"""


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def main(live: str = "") -> None:
    tl = json.loads(Path("demo/timeline.json").read_text(encoding="utf-8"))
    frames = Path("demo/build/frames")
    frames.mkdir(parents=True, exist_ok=True)
    server = subprocess.Popen([sys.executable, "-m", "http.server", "8765"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    n = 0
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            ctx = browser.new_context(viewport={"width": W, "height": H}, device_scale_factor=SCALE)
            site = ctx.new_page()
            site.goto("http://127.0.0.1:8765/web/index.html")
            site.wait_for_selector(".clip .wave b")
            site.evaluate(SITE_JS)
            site.evaluate("demoInit()")
            site.wait_for_timeout(800)
            y = 0.0
            for sc in tl["scenes"]:
                dur = sc["end"] - sc["start"]
                subs = [s for s in tl["subtitles"] if sc["start"] <= s["start"] < sc["end"]]
                rel = [s["start"] - sc["start"] for s in subs]
                count = round(dur * FPS)
                if sc["id"] in SITE_SCENES:
                    page = site
                    target = {
                        "hook": 0, "idea": site.evaluate("topOf('#compare', -150)"),
                        "listen": site.evaluate("topOf('.clip', -96)"),
                        "mechanism": site.evaluate("topOf('#how', -30)"),
                        "guards": site.evaluate("topOf('#how', -30)"),
                        "result": site.evaluate("topOf('.proof', -120)"),
                        "ci": site.evaluate("topOf('#ci', -230)"),
                    }[sc["id"]]
                    if sc["id"] == "hook":
                        y0, target = 0.0, 40.0
                    else:
                        y0 = y
                    for i in range(count):
                        t = i / FPS
                        k = ease(t / (dur if sc["id"] == "hook" else 1.4))
                        yy = y0 + (target - y0) * k
                        page.evaluate(f"window.scrollTo(0, {yy})")
                        act(page, sc["id"], t, rel, sc.get("lead", 0))
                        page.screenshot(path=str(frames / f"{n:05d}.jpg"), type="jpeg", quality=92)
                        n += 1
                    y = target
                    act(page, "clear", 0, [], 0)
                else:
                    page = ctx.new_page()
                    url = f"http://127.0.0.1:8765/demo/scenes/scene.html?s={'chain' if sc['id']=='chain' else sc['id']}"
                    if live:
                        url += "&live=" + live
                    page.goto(url)
                    page.wait_for_function("window.ready === true")
                    page.wait_for_timeout(300)
                    for i in range(count):
                        page.evaluate(f"frame({i / FPS}, {dur})")
                        page.screenshot(path=str(frames / f"{n:05d}.jpg"), type="jpeg", quality=92)
                        n += 1
                    page.close()
                print(sc["id"], "frames up to", n, flush=True)
            browser.close()
    finally:
        server.terminate()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frames / "%05d.jpg"),
                    "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "demo/build/picture.mp4"], check=True)
    print("picture.mp4", n, "frames", n / FPS, "s")


def act(page, scene: str, t: float, rel: list[float], lead: float) -> None:
    """Scene-specific state for the real page at time t (seconds into the scene)."""
    def during(i: int) -> bool:
        return i < len(rel) and rel[i] <= t < (rel[i + 1] if i + 1 < len(rel) else 1e9)

    if scene == "listen":
        # The clip plays for the first `lead` seconds: the first card's waveform fills.
        page.evaluate(f"""(() => {{
          const c = document.querySelector('.clip'); const bs = [...c.querySelectorAll('.wave b')];
          const f = {min(t, lead)} / 19.93; bs.forEach((b, i) => b.classList.toggle('on', i / bs.length < f));
          c.querySelector('.play').innerHTML = {str(t < lead).lower()} ? '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>' : '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l13-7.5z"/></svg>';
          const a = c.querySelectorAll('.ans');
          mark([a[0], a[1]], [{str(during(1)).lower()}, {str(during(2) or during(3)).lower()}]);
        }})()""")
    elif scene == "mechanism":
        page.evaluate(f"mark([document.querySelector('.formula')], [{str(t >= (rel[1] if len(rel) > 1 else 99)).lower()}])")
    elif scene == "guards":
        page.evaluate(f"mark([...document.querySelectorAll('.step')].slice(0, 3), [{str(during(0)).lower()}, {str(during(1)).lower()}, {str(during(2)).lower()}])")
    elif scene == "result":
        page.evaluate(f"mark([...document.querySelectorAll('#proof-table tr')].slice(1, 3), [{str(during(0)).lower()}, {str(during(1) or during(2)).lower()}])")
    elif scene == "ci":
        page.evaluate(f"mark([document.querySelector('#ci')], [{str(t > 0.8).lower()}])")
    elif scene == "clear":
        page.evaluate("document.querySelectorAll('.hl').forEach(e => e.classList.remove('hl'))")


if __name__ == "__main__":
    main(*sys.argv[1:])
