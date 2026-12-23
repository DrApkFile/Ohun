"""Score Whisper models (CTranslate2 folders or names) on the natural voice
notes the subnet scores on (data_demo), with the validator's rule. Each clip is
scored clean and with one validator perturbation drawn from a fixed seed.
Prints only scores."""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ohun.audio import Perturbation, load_wave, perturb  # noqa: E402
from ohun.miner import WhisperTranscriber  # noqa: E402
from ohun.scoring import score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=path_or_whisper_name")
    ap.add_argument("--data", default="data_demo")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="natural_eval.json")
    a = ap.parse_args()
    clips = [json.loads(l) for l in open(Path(a.data) / "manifest.jsonl", encoding="utf-8")]
    clips = clips[: a.limit] if a.limit else clips
    results = {}
    for spec in a.models:
        name, path = spec.split("=", 1)
        t = WhisperTranscriber(path, device="cpu")
        rng = np.random.default_rng(20261223)
        rows = {"clean": [], "perturbed": []}
        for c in clips:
            w = load_wave(str(Path(a.data) / c["audio"]))
            for kind, wave in (("clean", w), ("perturbed", perturb(w, Perturbation.draw(rng), rng))):
                s = score(c["reference"], t.transcribe(wave, "en-yo"))
                if s.other_tokens:
                    rows[kind].append(1 - s.other_error)
        results[name] = {k: {"clips": len(v), "yoruba_right": round(statistics.fmean(v), 4)} for k, v in rows.items()}
        print(name, results[name], flush=True)
    Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
