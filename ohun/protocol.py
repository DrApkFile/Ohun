"""The one request a validator sends a miner, and the one reply."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

TRANSCRIBE_PATH = "/transcribe"


class TranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(min_length=8, max_length=64)
    audio_wav_b64: str = Field(max_length=2_000_000)
    pair: str = Field(default="en-yo", pattern=r"^en-[a-z]{2,3}$")


class TranscribeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str
    transcript: str = Field(max_length=4000)
