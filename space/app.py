"""Ohùn try-it server: transcribe a judge's own voice note with the two models
the miners on subnet 753 run, score both when the judge gives the words, and
read the live subnet from Bittensor testnet. No wallet, no account.

Runs on a free Hugging Face Space (CPU). Read-only toward the chain.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import time
from collections import defaultdict, deque

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ohun.miner import WhisperTranscriber, load_transcriber
from ohun.scoring import normalise, score, tag_token

NETUID = int(os.environ.get("OHUN_NETUID", "753"))
NETWORK = os.environ.get("OHUN_NETWORK", "test")
MODELS = [
    {"id": "stock", "label": "Stock Whisper base", "model": os.environ.get("OHUN_STOCK", "base")},
    {"id": "tuned", "label": "Yoruba-tuned Whisper small", "model": os.environ.get("OHUN_TUNED", "hf:oluwagbotty/whisper-small-yoruba")},
]
MAX_BYTES = 6_000_000
MAX_SECONDS = 30.0
PER_MINUTE = 6

app = FastAPI(title="Ohùn try-it", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"https://([a-z0-9-]+\.)*vercel\.app|http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["GET", "POST"], allow_headers=["*"],
)

# OHUN_MODELS picks which models this server loads (the page gets stock from Groq).
_wanted = {x.strip() for x in os.environ.get("OHUN_MODELS", "stock,tuned").split(",") if x.strip()}
MODELS = [m for m in MODELS if m["id"] in _wanted]
# A hard daily cap so bots can't spend the hosting credit. On Modal the count
# lives in a modal.Dict so every container shares it; elsewhere it is in memory.
DAILY_CAP = int(os.environ.get("OHUN_DAILY_CAP", "0"))  # 0 = no cap
_day_count: dict[str, int] = {}


def _count_today() -> None:
    if not DAILY_CAP:
        return
    day = time.strftime("%Y-%m-%d", time.gmtime())
    store = _day_count
    if os.environ.get("OHUN_CAP_DICT"):
        import modal

        store = modal.Dict.from_name(os.environ["OHUN_CAP_DICT"], create_if_missing=True)
    n = int(store.get(day, 0))
    if n >= DAILY_CAP:
        raise HTTPException(429, "Today's free transcriptions are used up. Tap a sample voice note to see the testnet results.")
    store[day] = n + 1


_models: dict[str, object] = {}
_lock = asyncio.Lock()
_hits: dict[str, deque] = defaultdict(deque)
_mg_cache: dict = {"at": 0.0, "data": None}


DEVICE = os.environ.get("OHUN_DEVICE", "cpu")


def load_models() -> None:
    """Load each model once (safe to call twice)."""
    for m in MODELS:
        if m["id"] in _models:
            continue
        if DEVICE == "cuda" and not m["model"].startswith("hf:"):
            _models[m["id"]] = WhisperTranscriber(m["model"], device="cuda", compute_type="int8_float16")
        else:
            _models[m["id"]] = load_transcriber(m["model"])


def warm_up() -> None:
    """One short run, so a judge's first voice note doesn't pay the
    first-inference cost. The page pings /api/health as it loads, which starts
    the server and this warm-up while the judge reads."""
    quiet = np.zeros(16000 * 2, np.float32)
    for t in _models.values():
        t.transcribe(quiet, "en-yo")


@app.on_event("startup")
def _load() -> None:
    load_models()
    if os.environ.get("OHUN_WARM_ON_STARTUP", "1") == "1":
        warm_up()


def _decode(raw: bytes) -> np.ndarray:
    """Any audio the browser can make (webm, ogg, mp3, wav) -> 16 kHz mono float32."""
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-t", str(MAX_SECONDS), "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
        input=raw, capture_output=True, timeout=60,
    )
    if p.returncode != 0 or not p.stdout:
        raise HTTPException(422, "That file isn't audio we can read.")
    wave = np.frombuffer(p.stdout, np.float32)
    if len(wave) < 16000 * 0.5:
        raise HTTPException(422, "That clip is too short.")
    return wave


def _limit(ip: str) -> None:
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= PER_MINUTE:
        raise HTTPException(429, "Too many tries in a minute. Wait a moment.")
    q.append(now)


@app.get("/api/health")
def health() -> dict:
    return {"ready": len(_models) == len(MODELS), "device": DEVICE, "models": [m["label"] for m in MODELS]}


@app.post("/api/transcribe")
async def transcribe(request: Request, audio: UploadFile = File(...), reference: str = Form(""), pair: str = Form("en-yo"), model: str = Form("all")) -> dict:
    _limit(request.headers.get("x-forwarded-for", request.client.host if request.client else "?").split(",")[0].strip())
    raw = await audio.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "That file is too big. Keep it under 30 seconds.")
    wave = await asyncio.to_thread(_decode, raw)
    await asyncio.to_thread(_count_today)
    reference = reference.strip()[:2000]
    out = []
    chosen = [m for m in MODELS if model in ("all", m["id"])]
    if not chosen:
        raise HTTPException(422, "Unknown model.")
    async with _lock:  # one clip at a time on a small machine
        for m in chosen:
            t0, c0 = time.monotonic(), time.process_time()
            text = await asyncio.to_thread(_models[m["id"]].transcribe, wave, pair)
            row = {"id": m["id"], "label": m["label"], "transcript": text, "seconds": round(time.monotonic() - t0, 1),
                   "cpu_seconds": round(time.process_time() - c0, 1)}  # what the host bills for
            if reference:
                s = score(reference, text, None, pair)
                row.update(reward=s.reward, other_error=s.other_error, english_error=s.english_error,
                           hits=list(s.hits), tokens=list(s.reference_tokens), langs=list(s.reference_langs))
            else:
                words = normalise(text).split()
                row.update(words=[{"w": w, "lang": tag_token(w, pair)} for w in words])
            out.append(row)
    return {"seconds_of_audio": round(len(wave) / 16000, 1), "scored": bool(reference), "results": out}


@app.get("/api/metagraph")
async def metagraph() -> dict:
    if time.time() - _mg_cache["at"] < 30 and _mg_cache["data"]:
        return _mg_cache["data"]
    import bittensor as bt

    try:
        async with bt.Subtensor(NETWORK) as chain:
            mg = await asyncio.wait_for(chain.subnets.metagraph(NETUID, commitments=False), 30)
    except Exception as exc:  # chain unreachable: say so, never invent numbers
        raise HTTPException(503, f"Can't reach Bittensor {NETWORK} right now ({type(exc).__name__}).")
    data = {
        "network": NETWORK, "netuid": NETUID, "block": mg.block, "tempo": mg.tempo, "read_at": time.time(),
        "owner_hotkey": mg.owner_hotkey,
        "neurons": [{
            "uid": n.uid, "hotkey": n.hotkey, "validator": bool(n.validator_permit), "serving": bool(n.axon),
            "incentive": float(n.incentive), "stake": str(getattr(n, "stake", "")),
        } for n in mg.neurons],
    }
    _mg_cache.update(at=time.time(), data=data)
    return data
