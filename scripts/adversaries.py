"""Cheating miners, run on purpose to show what the incentive pays them.

- english:  transcribes in English only, the cheapest way to sound fluent.
- replay:   keeps every public clip's transcript and answers by looking the
            audio up, the way a miner would game a fixed public test set.
- clone:    a second hotkey running the same model as an honest miner.

None of these belongs in a real miner. They exist so the run record can show
the reward each strategy earns next to honest miners on the same clips.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ohun.audio import load_wave


def _key(wave: np.ndarray) -> str:
    q = np.round(np.asarray(wave, np.float32) * 32767).astype(np.int16)
    return hashlib.sha256(q.tobytes()).hexdigest()


class EnglishOnly:
    def __init__(self, model: str = "base"):
        from faster_whisper import WhisperModel

        self._m = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, wave: np.ndarray, pair: str) -> str:
        segs, _ = self._m.transcribe(wave, language="en", beam_size=5)
        return " ".join(s.text.strip() for s in segs).strip()


class Replay:
    """Answers from a lookup table of the public clips' audio fingerprints."""

    def __init__(self, manifest: str):
        base = Path(manifest).parent
        self._table: dict[str, str] = {}
        for line in Path(manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                self._table[_key(load_wave(str(base / row["audio"])))] = row["reference"]
        self.lookups = 0
        self.hits = 0

    def transcribe(self, wave: np.ndarray, pair: str) -> str:
        self.lookups += 1
        ref = self._table.get(_key(wave))
        if ref is not None:
            self.hits += 1
            return ref
        return ""  # no match: nothing to say


def load(spec: str, manifest: str, shared: dict):
    kind, _, arg = spec.partition(":")
    if kind == "english":
        return EnglishOnly(arg or "base")
    if kind == "replay":
        return Replay(manifest)
    if kind == "clone":
        return shared[arg]  # literally the honest miner's model object
    raise ValueError(f"unknown adversary {spec!r}")
