import numpy as np
import pytest

from ohun.audio import SAMPLE_RATE, Perturbation, from_wav_b64, perturb, to_wav_b64


def tone(seconds=1.0):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_two_requests_for_the_same_clip_never_send_the_same_bytes():
    rng = np.random.default_rng(7)
    w = tone()
    a = to_wav_b64(perturb(w, Perturbation.draw(rng), rng))
    b = to_wav_b64(perturb(w, Perturbation.draw(rng), rng))
    assert a != b


def test_perturbation_keeps_length_close_and_audio_in_range():
    rng = np.random.default_rng(1)
    w = tone(2.0)
    p = Perturbation.draw(rng)
    out = perturb(w, p, rng)
    assert abs(out.size - w.size / p.speed - p.lead_silence_s * SAMPLE_RATE) < 2
    assert np.max(np.abs(out)) <= 1.0


def test_wav_round_trip_and_length_limit():
    w = tone(0.5)
    back = from_wav_b64(to_wav_b64(w))
    assert back.size == w.size
    with pytest.raises(ValueError):
        from_wav_b64(to_wav_b64(tone(31)))
