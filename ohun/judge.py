"""Judge page: hear a real voice note, see who got the Yoruba words right.

Serves the same page as the static site, built live from the validator's run
record, plus the live testnet metagraph. Read-only: no wallet, no account,
nothing to sign.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse

from .scoring import score
from .site_data import page_data

STATIC = Path(__file__).parent / "judge_static"


def latest_rounds(evidence: Path, limit: int = 50) -> list[dict]:
    if not evidence.exists():
        return []
    lines = evidence.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(l) for l in lines if l.strip()]


def build_app(evidence: Path, baseline: Path, audio_dir: Path, metagraph=None, run: Path | None = None) -> FastAPI:
    app = FastAPI(title="Ohùn", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "site.html").read_text(encoding="utf-8")

    @app.get("/ohun-mark.svg")
    def mark():
        return FileResponse(STATIC / "ohun-mark.svg", media_type="image/svg+xml")

    @app.get("/data.json")
    def data() -> dict:
        if run is None or not run.exists():
            raise HTTPException(404, "no run record yet")
        return page_data(json.loads(run.read_text(encoding="utf-8")), audio_dir.parent)

    @app.get("/clips/{clip_id}.wav")
    def clip_audio(clip_id: str):
        return audio(clip_id)

    @app.get("/api/clips")
    def clips() -> list[dict]:
        base = json.loads(baseline.read_text(encoding="utf-8")) if baseline.exists() else {}
        best: dict[str, dict] = {}
        for rec in latest_rounds(evidence, 500):
            top = max(rec["miners"], key=lambda m: m["final_reward"], default=None)
            if top and top["transcript"]:
                best[rec["clip_id"]] = {
                    "reference": rec["reference"], "top": top,
                    "block": rec.get("block"), "pair": rec.get("pair", "en-yo"),
                }
        out = []
        for clip_id, b in best.items():
            ref = b["reference"]
            pair = b.get("pair", "en-yo")
            miner = score(ref, b["top"]["transcript"], pair=pair)
            row = {
                "clip_id": clip_id,
                "audio": f"/audio/{clip_id}.wav",
                "tokens": list(miner.reference_tokens),
                "langs": list(miner.reference_langs),
                "miner": {
                    "uid": b["top"]["uid"],
                    "transcript": b["top"]["transcript"],
                    "yoruba_error": miner.yoruba_error,
                    "wer": miner.wer,
                    "hits": list(miner.hits),
                    "block": b["block"],
                },
            }
            if clip_id in base:
                s = score(ref, base[clip_id]["transcript"], pair=pair)
                row["baseline"] = {
                    "model": base[clip_id]["model"],
                    "transcript": base[clip_id]["transcript"],
                    "yoruba_error": s.yoruba_error,
                    "wer": s.wer,
                    "hits": list(s.hits),
                }
            out.append(row)
        return out

    @app.get("/api/metagraph")
    def live() -> dict:
        if metagraph is None:
            raise HTTPException(503, "chain not configured")
        mg = metagraph()
        return {
            "netuid": mg.netuid,
            "block": mg.block,
            "neurons": [
                {"uid": n.uid, "incentive": n.incentive, "validator": n.validator_permit, "serving": bool(n.axon)}
                for n in mg.neurons
            ],
        }

    @app.get("/audio/{clip_id}.wav")
    def audio(clip_id: str):
        path = (audio_dir / f"{clip_id}.wav").resolve()
        if audio_dir.resolve() not in path.parents or not path.exists():
            raise HTTPException(404)
        return FileResponse(path, media_type="audio/wav")

    return app


def main() -> None:  # pragma: no cover
    import uvicorn
    import bittensor as bt

    ap = argparse.ArgumentParser(description="Serve the Ohùn judge page")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="test")
    ap.add_argument("--evidence", default="evidence/rounds.jsonl")
    ap.add_argument("--baseline", default="evidence/baseline.json")
    ap.add_argument("--audio-dir", default="data/clips")
    ap.add_argument("--run", default="evidence/testnet_run.json", help="run record from scripts/testnet_round.py")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args()
    chain = bt.Subtensor(args.network)
    app = build_app(
        Path(args.evidence), Path(args.baseline), Path(args.audio_dir),
        metagraph=lambda: chain.subnets.metagraph(args.netuid, commitments=False),
        run=Path(args.run),
    )
    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
