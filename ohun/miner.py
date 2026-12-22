"""Miner: an HTTP endpoint that transcribes English-Yoruba voice notes.

Only hotkeys that hold a validator permit on the subnet may call it. Every
request must carry a fresh btauth/1 signature bound to this miner's hotkey, so
another miner cannot use this endpoint to copy its answers.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from typing import Callable, Protocol

import bittensor as bt
import numpy as np
from fastapi import FastAPI, HTTPException, Request

from .audio import from_wav_b64
from .pairs import get_pair
from .protocol import TRANSCRIBE_PATH, TranscribeReply, TranscribeRequest

log = logging.getLogger("ohun.miner")


class Transcriber(Protocol):
    def transcribe(self, wave: np.ndarray, pair: str) -> str: ...


class WhisperTranscriber:
    """faster-whisper backend. Any Whisper checkpoint converted to CTranslate2
    works; a Yoruba-English fine-tune is where miners compete."""

    def __init__(self, model: str, device: str = "auto", compute_type: str = "int8", cpu_threads: int = 0):
        from faster_whisper import WhisperModel  # optional dependency

        # cpu_threads 0 lets CTranslate2 choose; containers with a fractional
        # CPU request can make it pick one thread, so hosts may set it.
        self._model = WhisperModel(model, device=device, compute_type=compute_type, cpu_threads=cpu_threads)

    def transcribe(self, wave: np.ndarray, pair: str) -> str:
        # Decode in the non-English language: Whisper keeps English words it
        # hears, while forcing English drops the other language entirely.
        language = get_pair(pair).other
        segments, _ = self._model.transcribe(wave, language=language, beam_size=5)
        return " ".join(s.text.strip() for s in segments).strip()


class HFTranscriber:
    """Hugging Face Transformers backend, for checkpoints that are not in
    CTranslate2 format (most community fine-tunes)."""

    def __init__(self, model: str):
        from transformers import pipeline  # optional dependency

        self._pipe = pipeline("automatic-speech-recognition", model=model, device="cpu")

    def transcribe(self, wave: np.ndarray, pair: str) -> str:
        out = self._pipe({"raw": wave, "sampling_rate": 16_000}, return_timestamps=False)
        return str(out["text"]).strip()


def load_transcriber(model: str) -> Transcriber:
    """``hf:<repo>`` loads a Transformers checkpoint; anything else is a
    faster-whisper model name or path."""
    if model.startswith("hf:"):
        return HFTranscriber(model[3:])
    import os

    return WhisperTranscriber(model, device="cpu", cpu_threads=int(os.environ.get("OHUN_CPU_THREADS", "0")))


def build_app(
    my_hotkey: str,
    transcriber: Transcriber,
    trusted_validators: Callable[[], dict[str, int]],
) -> FastAPI:
    """``trusted_validators`` returns {hotkey ss58: crypto type} from the chain."""
    app = FastAPI(title="Ohùn miner", docs_url=None, redoc_url=None)
    lock = asyncio.Lock()  # one transcription at a time per process

    @app.post(TRANSCRIBE_PATH)
    async def transcribe(request: Request) -> TranscribeReply:
        body = await request.body()
        trusted = trusted_validators()
        sender = request.headers.get(bt.http_auth.HEADER_HOTKEY, "")
        if sender not in trusted:
            raise HTTPException(403, "sender is not a validator on this subnet")
        try:
            bt.http_auth.verify(
                request.headers,
                body,
                method="POST",
                path=request.url.path,
                self_hotkey_ss58=my_hotkey,
                expected_crypto_type=trusted[sender],
            )
        except bt.http_auth.AuthError as exc:
            raise HTTPException(401, type(exc).__name__) from None
        try:
            req = TranscribeRequest.model_validate_json(body)
            get_pair(req.pair)
            wave = from_wav_b64(req.audio_wav_b64)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        async with lock:
            text = await asyncio.to_thread(transcriber.transcribe, wave, req.pair)
        return TranscribeReply(request_id=req.request_id, transcript=text[:4000])

    return app


def main() -> None:  # pragma: no cover - needs a chain and a model
    import uvicorn

    ap = argparse.ArgumentParser(description="Run an Ohùn miner")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="test")
    ap.add_argument("--wallet", required=True, help="coldkey/hotkey")
    ap.add_argument("--model", default="small", help="faster-whisper name, or hf:<repo> for a Transformers checkpoint")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--public-ip", required=True)
    args = ap.parse_args()

    wallet = bt.Wallet(args.wallet)
    me = wallet.hotkey.ss58_address
    chain = bt.Subtensor(args.network)
    chain.execute(bt.ServeAxon(netuid=args.netuid, ip=args.public_ip, port=args.port), wallet)

    cache: dict[str, int] = {}

    def refresh() -> None:
        mg = chain.subnets.metagraph(args.netuid, commitments=False)
        cache.clear()
        # Validator-permit holders, plus the subnet owner's hotkey: on a new
        # subnet the owner validates before the first epoch hands out permits.
        cache.update({n.hotkey: bt.CRYPTO_SR25519 for n in mg.neurons if n.validator_permit})
        cache[mg.owner_hotkey] = bt.CRYPTO_SR25519

    refresh()
    app = build_app(me, load_transcriber(args.model), lambda: cache)

    @app.on_event("startup")
    async def _periodic() -> None:
        async def loop() -> None:
            while True:
                await asyncio.sleep(120)
                try:
                    await asyncio.to_thread(refresh)
                except Exception:  # keep serving with the last known set
                    log.exception("metagraph refresh failed")

        asyncio.create_task(loop())

    uvicorn.run(app, host="0.0.0.0", port=args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
