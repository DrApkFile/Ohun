"""Build the static Ohùn page from real runs: site/index.html, site/data.json
and the clips that were scored. Every number on the page comes from a run
record; nothing is typed in by hand.

  python scripts/build_site.py --run runs/testnet-753-2026-12-21/testnet_run.json \
      --data data_demo --ci evidence/localnet_run.json
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from ohun.site_data import page_data

ROOT = Path(__file__).resolve().parent.parent


CHEAT_LABELS = {
    "base": ("Honest", "Stock Whisper base"),
    "clone": ("Copy", "Second copy of the tuned miner, on another hotkey"),
    "english": ("Cheat", "Answers in English only"),
    "replay": ("Cheat", "Replays the public transcript it has on file"),
}


def cheat_summary(ev: dict) -> dict:
    """What the cheating-miner run shows, straight from its record."""
    mean, weights = ev["mean_final_reward"], ev["weights"]
    rows = []
    for m in ev["miners"]:
        kind = m["model"].split(":")[0]
        role, label = CHEAT_LABELS.get(kind, ("Honest", "Yoruba-tuned Whisper small"))
        rows.append({"uid": m["uid"], "role": role, "label": label, "mean_score": mean.get(str(m["uid"]), 0.0),
                     "weight": weights.get(str(m["uid"]), 0.0)})
    replay = next(iter(ev.get("replay_lookups", {}).values()), {})
    b = ev.get("batch", {})
    return {"netuid": ev.get("netuid"), "rounds": replay.get("lookups"), "miners": rows,
            "replay_hits": replay.get("hits"), "weights_tx": ev.get("set_weights", {}).get("extrinsic_id"),
            "batch_tx": b.get("commit", {}).get("extrinsic_id"), "batch_verified": b.get("verified"),
            "batch_digest": b.get("digest")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs/testnet-753-2026-12-21/testnet_run.json")
    ap.add_argument("--data", default="data_demo")
    ap.add_argument("--ci", default=None, help="localnet run record from CI, shown as the per-push check")
    ap.add_argument("--out", default="site")
    ap.add_argument("--api", default=None, help="tuned-model server address, e.g. the Modal URL; leave out while it is off")
    ap.add_argument("--cheats", default=None, help="testnet run with cheating miners, shown on the page")
    ap.add_argument("--try", dest="try_it", action="store_true", help="show the try-it box (stock model via /api/stock on Vercel)")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = json.loads(Path(a.run).read_text(encoding="utf-8"))
    ci = json.loads(Path(a.ci).read_text(encoding="utf-8")) if a.ci and Path(a.ci).exists() else None
    data = page_data(ev, Path(a.data), out_dir, ci, a.api)
    data["try"] = bool(a.try_it)
    if a.cheats:
        data["cheats"] = cheat_summary(json.loads(Path(a.cheats).read_text(encoding="utf-8")))
    (out_dir / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(ROOT / "ohun" / "judge_static" / "site.html", out_dir / "index.html")
    shutil.copy(ROOT / "ohun" / "judge_static" / "ohun-mark.svg", out_dir / "ohun-mark.svg")
    shutil.copy(ROOT / "ohun" / "judge_static" / "scoring.js", out_dir / "scoring.js")
    (out_dir / "api").mkdir(exist_ok=True)
    shutil.copy(ROOT / "ohun" / "judge_static" / "api" / "stock.mjs", out_dir / "api" / "stock.mjs")
    print(f"site built: {len(data['clips'])} clips, {sum(1 for c in data['clips'] if c['audio'])} with audio")


if __name__ == "__main__":
    main()
