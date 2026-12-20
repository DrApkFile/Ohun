"""Run an off-the-shelf Whisper over the held-out clips, untouched, so the
judge page can show what a stock model does with the same voice notes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audio import load_wave
from .miner import WhisperTranscriber
from .validator import load_manifest


def main() -> None:  # pragma: no cover - needs model weights
    ap = argparse.ArgumentParser(description="Score a stock Whisper on the clips")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--out", default="evidence/baseline.json")
    args = ap.parse_args()
    model = WhisperTranscriber(args.model)
    out = {}
    for clip in load_manifest(args.manifest):
        out[clip.clip_id] = {"model": f"whisper-{args.model}", "transcript": model.transcribe(load_wave(clip.audio_path), clip.pair)}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    main()
