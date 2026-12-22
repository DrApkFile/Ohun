"""Clip batches the validator commits to on chain before using them.

Before a scoring run the validator hashes the batch it is about to send
(each clip's id, audio bytes and reference transcript, plus a random nonce)
and publishes the digest as a channel commitment from its hotkey. After the
run it publishes the batch file. Anyone can then recompute the digest and
read the commitment at its block, which proves the clips and their answers
were fixed before any miner replied: the validator could not swap in clips
that favour a friend after seeing answers. Clips can stay private until used
and be published only afterwards, so each batch is fresh to miners.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path

PREFIX = "ohun:batch:"
CHANNEL = 1  # the subnet owner's validator publishes batch digests here


@dataclass(frozen=True)
class BatchItem:
    clip_id: str
    audio_sha256: str
    reference_sha256: str


def item_for(clip_id: str, audio_path: str, reference: str) -> BatchItem:
    return BatchItem(
        clip_id,
        hashlib.sha256(Path(audio_path).read_bytes()).hexdigest(),
        hashlib.sha256(reference.encode("utf-8")).hexdigest(),
    )


def digest(items: list[BatchItem], nonce: str) -> str:
    body = json.dumps({"nonce": nonce, "items": [i.__dict__ for i in items]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def new_batch(items: list[BatchItem]) -> dict:
    nonce = secrets.token_hex(16)
    return {"nonce": nonce, "items": [i.__dict__ for i in items], "digest": digest(items, nonce)}


def commitment_text(batch: dict) -> str:
    return PREFIX + batch["digest"]


def verify(batch: dict, committed: str | None) -> bool:
    """True when the batch recomputes to its digest and that digest is what was committed."""
    items = [BatchItem(**i) for i in batch["items"]]
    return digest(items, batch["nonce"]) == batch["digest"] and committed == PREFIX + batch["digest"]
