"""Mix the finished demo: picture + AI narration + the real voice note + a
music bed (synthesised here, so it carries no licence) + burned-in subtitles.

  python demo/mix.py demo/build/picture.mp4 demo/build/ohun-demo.mp4
"""

from __future__ import annotations

import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 48000
BUILD = Path("demo/build")


def music(seconds: float) -> np.ndarray:
    """A soft pad and a quiet arpeggio over Am7 - Fmaj7 - C - G, 4 s per chord."""
    t = np.arange(int(seconds * SR)) / SR
    chords = [[57, 60, 64, 67], [53, 57, 60, 64], [48, 52, 55, 60], [55, 59, 62, 67]]
    hz = lambda m: 440 * 2 ** ((m - 69) / 12)
    left, right = np.zeros_like(t), np.zeros_like(t)
    bar = 4.0
    for k in range(int(seconds // bar) + 1):
        notes = chords[k % 4]
        a, b = int(k * bar * SR), min(len(t), int((k + 1) * bar * SR + 1.5 * SR))
        if a >= len(t):
            break
        tt = t[a:b] - k * bar
        env = np.minimum(1, tt / 1.2) * np.exp(-np.maximum(0, tt - bar) * 2.5)
        for m in notes:
            f = hz(m)
            left[a:b] += env * (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt)) / 4
            right[a:b] += env * (np.sin(2 * np.pi * f * 1.003 * tt) + 0.25 * np.sin(4 * np.pi * f * 1.003 * tt)) / 4
        bass = env * 0.5 * np.sin(2 * np.pi * hz(notes[0] - 12) * tt)
        left[a:b] += bass; right[a:b] += bass
        for j, m in enumerate([notes[0] + 12, notes[2] + 12, notes[1] + 12, notes[3] + 12] * 2):
            s = a + int(j * 0.5 * SR)
            e = min(len(t), s + int(0.9 * SR))
            if s >= len(t):
                break
            ts = t[s:e] - t[s]
            pl = 0.18 * np.exp(-ts * 5) * np.sin(2 * np.pi * hz(m) * ts)
            left[s:e] += pl * (0.8 if j % 2 else 1.0); right[s:e] += pl * (1.0 if j % 2 else 0.8)
    st = np.stack([left, right], 1)
    st /= np.abs(st).max() + 1e-9
    fade = np.minimum(1, np.minimum(t / 2.0, (seconds - t) / 3.0))[:, None]
    return (st * fade * 0.5).astype(np.float32)


def load(path: Path) -> np.ndarray:
    a, r = sf.read(path, dtype="float32", always_2d=True)
    a = a.mean(1)
    if r != SR:
        idx = np.arange(int(len(a) * SR / r)) * r / SR
        a = np.interp(idx, np.arange(len(a)), a).astype(np.float32)
    return a


def ass_time(s: float) -> str:
    h, s = divmod(s, 3600); m, s = divmod(s, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def subtitles(tl: dict) -> Path:
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Inter,40,&H00FFFFFF,&H00FFFFFF,&H00000000,&H3010100E,0,0,0,0,100,100,0,0,3,12,0,2,260,260,44,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    rows = [f"Dialogue: 0,{ass_time(s['start'])},{ass_time(s['end'] + 0.25)},Sub,,0,0,0,,{s['text']}" for s in tl["subtitles"]]
    p = BUILD / "subs.ass"
    p.write_text(head + "\n".join(rows) + "\n", encoding="utf-8")
    return p


def main(picture: str, out: str) -> None:
    tl = json.loads(Path("demo/timeline.json").read_text(encoding="utf-8"))
    dur = tl["duration"]
    n = int(dur * SR)
    voice = np.zeros(n, np.float32)
    v = load(BUILD / "narration.wav")
    voice[: min(n, len(v))] = v[:n]
    # The real voice note that the listen scene plays, at its own volume.
    data = json.loads(Path("web/data.json").read_text(encoding="utf-8"))
    listen = next(s for s in tl["scenes"] if s["id"] == "listen")
    clip = load(Path("web") / data["clips"][0]["audio"])[: int((listen["lead"] - 0.4) * SR)]
    clip *= np.minimum(1, np.minimum(np.arange(len(clip)) / (0.05 * SR), (len(clip) - np.arange(len(clip))) / (0.4 * SR)))
    s = int((listen["start"] + 0.2) * SR)
    voice[s : s + len(clip)] += 0.9 * clip / (np.abs(clip).max() + 1e-9)
    voice = voice / (np.abs(voice).max() + 1e-9) * 0.9
    sf.write(BUILD / "voice.wav", voice, SR)
    sf.write(BUILD / "music.wav", music(dur), SR)
    subs = subtitles(tl)
    fc = ("[1:a]aformat=channel_layouts=stereo,asplit=2[v1][v2];"
          "[2:a]volume=0.55[m];[m][v1]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[md];"
          "[md][v2]amix=inputs=2:weights=1 1.6:normalize=0,alimiter=limit=0.95[a];"
          f"[0:v]ass={subs}[v]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", picture, "-i", str(BUILD / "voice.wav"), "-i", str(BUILD / "music.wav"),
                    "-filter_complex", fc, "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out], check=True)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
