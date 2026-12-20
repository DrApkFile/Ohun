"""Audio helpers: WAV encoding and the validator's per-request perturbation.

The validator never sends a clip exactly as it sits in the dataset. A light,
random change of speed, loudness, background noise and leading silence makes
an audio fingerprint lookup useless, while a person would still hear the same
words. Parameters are drawn from the validator's private generator.
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
MAX_SECONDS = 30.0


@dataclass(frozen=True)
class Perturbation:
    speed: float  # 0.92 to 1.08
    gain_db: float  # -4 to +4
    snr_db: float  # 18 to 35 dB of white noise
    lead_silence_s: float  # 0 to 0.4 s

    @classmethod
    def draw(cls, rng: np.random.Generator) -> "Perturbation":
        return cls(
            speed=float(rng.uniform(0.92, 1.08)),
            gain_db=float(rng.uniform(-4, 4)),
            snr_db=float(rng.uniform(18, 35)),
            lead_silence_s=float(rng.uniform(0, 0.4)),
        )


def perturb(wave: np.ndarray, p: Perturbation, rng: np.random.Generator) -> np.ndarray:
    """Return a changed copy of a mono float waveform at SAMPLE_RATE."""
    if wave.ndim != 1 or wave.size == 0:
        raise ValueError("expected a non-empty mono waveform")
    n_out = max(1, int(round(wave.size / p.speed)))
    x = np.interp(np.linspace(0, wave.size - 1, n_out), np.arange(wave.size), wave)
    x = x * (10 ** (p.gain_db / 20))
    power = float(np.mean(x**2)) or 1e-12
    noise = rng.normal(0.0, np.sqrt(power / (10 ** (p.snr_db / 10))), x.size)
    x = x + noise
    lead = np.zeros(int(p.lead_silence_s * SAMPLE_RATE))
    x = np.concatenate([lead, x])
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def load_wave(path: str) -> np.ndarray:
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if rate != SAMPLE_RATE:
        n_out = int(round(mono.size * SAMPLE_RATE / rate))
        mono = np.interp(
            np.linspace(0, mono.size - 1, n_out), np.arange(mono.size), mono
        ).astype(np.float32)
    return mono


def to_wav_b64(wave: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, wave, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def from_wav_b64(payload: str) -> np.ndarray:
    raw = base64.b64decode(payload, validate=True)
    data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
    wave = data.mean(axis=1)
    if wave.size > MAX_SECONDS * SAMPLE_RATE:
        raise ValueError("clip longer than allowed")
    return wave
