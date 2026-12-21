"""Synthesise the AI narration line by line with Piper and write the timeline
(demo/timeline.json) that the frame recorder and the mixer both follow."""

from __future__ import annotations

import json
import sys
import wave
from pathlib import Path

import numpy as np
from piper import PiperVoice

SAY = {"Ohùn": "Oh-hoon"}  # how the voice should say words it can't read
GAP = 0.35  # seconds between lines
SCENE_PAD = 0.8  # seconds after a scene's last line


def main(voice_path: str, out_dir: str = "demo/build") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    voice = PiperVoice.load(voice_path)
    script = json.loads(Path("demo/script.json").read_text(encoding="utf-8"))
    rate, pieces, t, scenes, subs = None, [], 0.0, [], []
    for sc in script:
        start = t
        lead = sc.get("lead", 0.3)
        pieces.append(np.zeros(int(lead * 22050), np.int16)); t += lead
        for line in sc["lines"]:
            said = line
            for a, b in SAY.items():
                said = said.replace(a, b)
            tmp = out / "line.wav"
            with wave.open(str(tmp), "wb") as w:
                voice.synthesize_wav(said, w)
            with wave.open(str(tmp)) as w:
                rate = w.getframerate()
                a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
            subs.append({"start": round(t, 3), "end": round(t + len(a) / rate, 3), "text": line})
            pieces.append(a); t += len(a) / rate
            pieces.append(np.zeros(int(GAP * rate), np.int16)); t += GAP
        tail = sc.get("tail", SCENE_PAD)
        pieces.append(np.zeros(int(tail * rate), np.int16)); t += tail
        scenes.append({"id": sc["id"], "start": round(start, 3), "end": round(t, 3), "lead": lead})
    voice_track = np.concatenate(pieces)
    with wave.open(str(out / "narration.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(voice_track.tobytes())
    Path("demo/timeline.json").write_text(json.dumps({"duration": round(t, 3), "scenes": scenes, "subtitles": subs}, indent=1, ensure_ascii=False))
    print(f"{t:.1f}s", [(s["id"], round(s["end"] - s["start"], 1)) for s in scenes])


if __name__ == "__main__":
    main(*sys.argv[1:])
