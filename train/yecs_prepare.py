"""Stream YECS once and write a training copy for Kaggle, without keeping the archive.

Writes into --out:
  audio/{train,validation}/<audio_id>.flac   16 kHz mono FLAC, same audio
  manifest-{train,validation}.jsonl          {"audio", "text", "speaker", "duration"}
  code/ohun/{__init__,pairs,scoring}.py      the validator's scoring rule
The test split has no transcripts and is skipped. Prints counts only; no
audio or transcript text, since this repo's CI logs are public.
"""

import argparse
import csv
import io
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yecs_stream import open_stream  # noqa: E402

SPLITS = {"train": "train", "val": "validation"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="cmo09pqp300gbnx07xcl42los")
    ap.add_argument("--out", default="yecs-kaggle")
    a = ap.parse_args()
    out = Path(a.out)
    for s in SPLITS.values():
        (out / "audio" / s).mkdir(parents=True, exist_ok=True)
    meta: dict[str, dict] = {}
    pending: dict[str, list] = {s: [] for s in SPLITS.values()}
    n_audio = 0
    with open_stream(a.dataset, os.environ["MDC_API_KEY"]) as stream, tarfile.open(fileobj=stream, mode="r|gz") as tar:
        for m in tar:
            if not m.isfile():
                continue
            parts = m.name.split("/")
            if m.name.endswith("_metadata.csv") and parts[-1].split("_")[0] in SPLITS:
                rows = csv.DictReader(io.StringIO(tar.extractfile(m).read().decode("utf-8")))
                for r in rows:
                    meta[r["file_name"].split("/")[-1]] = r
                continue
            if len(parts) >= 3 and parts[-2] in SPLITS and m.name.endswith(".wav"):
                split = SPLITS[parts[-2]]
                wave, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="int16")
                if wave.ndim > 1:
                    wave = wave.mean(axis=1).astype("int16")
                if sr != 16000:
                    sys.exit(f"unexpected sample rate {sr}; add resampling")
                name = Path(parts[-1]).stem + ".flac"
                sf.write(out / "audio" / split / name, wave, 16000, format="FLAC")
                pending[split].append((parts[-1], f"audio/{split}/{name}", len(wave) / 16000))
                n_audio += 1
                if n_audio % 10000 == 0:
                    print(f"... {n_audio} clips converted", flush=True)
    for split, items in pending.items():
        kept = 0
        with open(out / f"manifest-{split}.jsonl", "w", encoding="utf-8") as f:
            for wav_name, rel, secs in items:
                r = meta.get(wav_name)
                if not r or not r.get("prompt", "").strip():
                    continue
                f.write(json.dumps({"audio": rel, "text": r["prompt"].strip(), "speaker": r["speaker_id"],
                                    "duration": round(secs, 2)}, ensure_ascii=False) + "\n")
                kept += 1
        hours = sum(s for _, _, s in items) / 3600
        print(f"{split}: {kept} clips with transcripts, {hours:.1f} hours")
    code = out / "code" / "ohun"
    code.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1] / "ohun"
    (code / "__init__.py").write_text("")
    for f in ("pairs.py", "scoring.py"):
        shutil.copy(root / f, code / f)
    print("total size:", round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9, 2), "GB")


if __name__ == "__main__":
    main()
