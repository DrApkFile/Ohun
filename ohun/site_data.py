"""Turn a run record into the data the Ohùn page shows. Used by the static
site build and by the live judge server, so both show the same numbers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from .scoring import score

BARS = 72


def label(model: str) -> str:
    return "Yoruba-tuned Whisper small" if model.startswith("hf:") else f"Stock Whisper {model}"


def peaks(path: Path) -> tuple[list[float], float]:
    wave, rate = sf.read(path, dtype="float32", always_2d=False)
    if wave.ndim > 1:
        wave = wave.mean(axis=1)
    chunks = np.array_split(np.abs(wave), BARS)
    p = np.array([float(c.max()) if c.size else 0.0 for c in chunks])
    p = p / (p.max() or 1.0)
    return [round(float(x), 3) for x in p], round(len(wave) / rate, 2)


def clips_from(ev: dict, data_dir: Path, models: dict, out_dir: Path | None = None) -> list[dict]:
    langs_by_clip = {}
    manifest = data_dir / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                langs_by_clip[row["id"]] = row.get("langs")
    if out_dir is not None:
        (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    clips, seen = [], set()
    for r in ev.get("rounds", []):
        if r["clip_id"] in seen:
            continue
        seen.add(r["clip_id"])
        pair = r.get("pair", "en-yo")
        langs = langs_by_clip.get(r["clip_id"])
        rows = []
        for m in r["miners"]:
            s = score(r["reference"], m["transcript"] or "", langs, pair) if m["transcript"] is not None else None
            rows.append({
                "uid": m["uid"], "model": models.get(m["uid"], "?"), "transcript": m["transcript"],
                "seconds": m["seconds"], "final_reward": m["final_reward"],
                "other_error": s.other_error if s else None, "wer": s.wer if s else None,
                "hits": list(s.hits) if s else None,
            })
        ref = score(r["reference"], r["reference"], langs, pair)
        src = data_dir / "clips" / f"{r['clip_id']}.wav"
        clip = {"clip_id": r["clip_id"], "tokens": list(ref.reference_tokens),
                "langs": list(ref.reference_langs), "miners": rows, "audio": None}
        if src.exists():
            if out_dir is not None:
                shutil.copy(src, out_dir / "clips" / src.name)
            clip["audio"] = f"clips/{src.name}"
            clip["peaks"], clip["duration"] = peaks(src)
        clips.append(clip)
    return clips


def summary(ev: dict, models: dict) -> dict:
    """Per-miner averages over every round of a run."""
    out = []
    for m in ev.get("miners", []):
        uid = m["uid"]
        rows = [x for r in ev.get("rounds", []) for x in r["miners"] if x["uid"] == uid]
        right = [1 - x["other_error"] for x in rows if x.get("other_error") is not None]
        out.append({
            "uid": uid, "model": models[uid],
            "yoruba_right": sum(right) / len(right) if right else None,
            "mean_score": (ev.get("mean_final_reward") or {}).get(str(uid), (ev.get("mean_final_reward") or {}).get(uid)),
            "weight": (ev.get("weights") or {}).get(str(uid), (ev.get("weights") or {}).get(uid)),
            "incentive": (ev.get("incentive_after_epoch") or {}).get(str(uid), (ev.get("incentive_after_epoch") or {}).get(uid)),
            "rounds": len(rows),
        })
    return {"network": ev.get("network"), "netuid": ev.get("netuid"), "finished": ev.get("finished"),
            "spec_version": ev.get("spec_version"), "miners": out,
            "weights_tx": (ev.get("set_weights") or {}).get("extrinsic_id")}



def page_data(ev: dict, data_dir: Path, out_dir: Path | None = None, ci: dict | None = None, api: str | None = None) -> dict:
    models = {m["uid"]: label(m["model"]) for m in ev.get("miners", [])}
    data = {"run": summary(ev, models), "clips": clips_from(ev, data_dir, models, out_dir), "api": api}
    dataset = data_dir / "dataset.json"
    if dataset.exists():
        data["dataset"] = json.loads(dataset.read_text())
    if ci:
        data["ci"] = summary(ci, {m["uid"]: label(m["model"]) for m in ci.get("miners", [])})
        data["ci"]["git_commit"] = ci.get("git_commit")
    return data
