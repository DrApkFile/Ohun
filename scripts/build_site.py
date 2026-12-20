"""Build the static judge page from a real run: site/index.html, site/data.json
and the clips that were scored. Every number comes from the evidence file."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from ohun.scoring import score

ROOT = Path(__file__).resolve().parent.parent


def main(evidence: str = "evidence/localnet_run.json", data_dir: str = "data", out: str = "site") -> None:
    ev = json.loads(Path(evidence).read_text(encoding="utf-8"))
    def label(model: str) -> str:
        return f"Yoruba fine-tune ({model[3:]})" if model.startswith("hf:") else f"Stock Whisper {model}"

    models = {m["uid"]: label(m["model"]) for m in ev.get("miners", [])}
    langs_by_clip = {}
    manifest_path = Path(data_dir) / "manifest.jsonl"
    if manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                langs_by_clip[row["id"]] = row.get("langs")
    out_dir = Path(out)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    clips, seen = [], set()
    for r in ev.get("rounds", []):
        if r["clip_id"] in seen:
            continue
        seen.add(r["clip_id"])
        pair = r.get("pair", "en-yo")
        rows = []
        for m in r["miners"]:
            langs = langs_by_clip.get(r["clip_id"])
            s = score(r["reference"], m["transcript"] or "", langs, pair) if m["transcript"] is not None else None
            rows.append({
                "uid": m["uid"], "model": models.get(m["uid"], "?"), "transcript": m["transcript"],
                "seconds": m["seconds"], "final_reward": m["final_reward"],
                "other_error": s.other_error if s else None, "wer": s.wer if s else None,
                "hits": list(s.hits) if s else None,
            })
        ref = score(r["reference"], r["reference"], langs_by_clip.get(r["clip_id"]), pair)
        src = Path(data_dir) / "clips" / f"{r['clip_id']}.wav"
        if src.exists():
            shutil.copy(src, out_dir / "clips" / src.name)
        clips.append({"clip_id": r["clip_id"], "audio": f"clips/{src.name}", "tokens": list(ref.reference_tokens),
                      "langs": list(ref.reference_langs), "miners": rows})
    epochs = ev.get("epochs") or []
    data = {
        "netuid": ev.get("netuid"), "network": ev.get("network"), "spec_version": ev.get("spec_version"),
        "miners": [{**m, "model": models[m["uid"]]} for m in ev.get("miners", [])], "weights_on_chain": ev.get("weights_on_chain"),
        "incentive": ev.get("incentive_after_epoch"), "epoch_block": epochs[-1]["block"] if epochs else None,
        "mean_final_reward": ev.get("mean_final_reward"), "clips": clips,
        "run": {k: ev.get(k) for k in ("started", "finished", "git_commit")},
    }
    manifest = Path("evidence/manifest.json")
    if manifest.exists():
        data["manifest"] = json.loads(manifest.read_text())
    (out_dir / "data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(ROOT / "ohun" / "judge_static" / "site.html", out_dir / "index.html")
    print(f"site built: {len(clips)} clips")


if __name__ == "__main__":
    main(*sys.argv[1:])
