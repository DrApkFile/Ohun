"""Fetch a held-out clip set into data/ and write a manifest.

Sources:
  fleurs-yo   Google FLEURS, Yoruba (yo_ng), CC-BY-4.0, open. Monolingual
              Yoruba read speech: used to prove the pipeline end to end.

References are the dataset's own human transcriptions; nothing is edited.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import soundfile as sf

csv.field_size_limit(sys.maxsize)


def fetch_fleurs(out: Path, split: str, limit: int) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    repo = "google/fleurs"
    revision = HfApi().dataset_info(repo).sha
    tsv = hf_hub_download(repo, f"data/yo_ng/{split}.tsv", repo_type="dataset", revision=revision)
    rows = {}
    with open(tsv, encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            # id, file name, raw transcription, normalised transcription, ...
            rows[r[1]] = {"id": r[0], "raw": r[2]}
    tar_path = hf_hub_download(repo, f"data/yo_ng/audio/{split}.tar.gz", repo_type="dataset", revision=revision)
    clips_dir = out / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    seen = set()
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar:
            if len(manifest) >= limit:
                break
            name = Path(member.name).name
            if not member.isfile() or name not in rows or rows[name]["id"] in seen:
                continue
            row = rows[name]
            data, rate = sf.read(io.BytesIO(tar.extractfile(member).read()), dtype="float32", always_2d=True)
            if rate != 16000:
                continue  # FLEURS ships 16 kHz; skip anything else rather than guess
            clip_id = f"fleurs-yo-{row['id']}"
            sf.write(clips_dir / f"{clip_id}.wav", data.mean(axis=1).astype(np.float32), 16000)
            # FLEURS yo_ng is monolingual Yoruba: the dataset itself declares every
            # token Yoruba, so pass that instead of guessing from spelling.
            from ohun.scoring import normalise
            n_tokens = len(normalise(row["raw"]).split())
            manifest.append({"id": clip_id, "audio": f"clips/{clip_id}.wav", "reference": row["raw"],
                             "pair": "en-yo", "langs": ["yo"] * n_tokens})
            seen.add(row["id"])
    (out / "manifest.jsonl").write_text(
        "".join(json.dumps(m, ensure_ascii=False) + "\n" for m in manifest), encoding="utf-8"
    )
    return {"source": repo, "config": "yo_ng", "split": split, "revision": revision, "clips": len(manifest)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["fleurs-yo"], default="fleurs-yo")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    info = fetch_fleurs(Path(args.out), args.split, args.limit)
    (Path(args.out) / "dataset.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
