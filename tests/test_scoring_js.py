"""The page scores a judge's own voice note in the browser with scoring.js.
It must agree with ohun/scoring.py, the rule validators use, token for token."""

import glob
import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from ohun.scoring import score

ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "ohun" / "judge_static" / "scoring.js"


def _pairs() -> list[dict]:
    rng = random.Random(7)
    pairs = []
    for f in sorted(glob.glob(str(ROOT / "runs" / "*" / "rounds.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            for m in r["miners"]:
                pairs.append((r["reference"], m.get("transcript") or ""))
    refs = sorted({p[0] for p in pairs})
    for ref in refs:  # edited copies of each reference, to exercise alignment ties
        words = ref.split()
        for _ in range(8):
            v = list(words)
            for _ in range(max(1, len(v) // 4)):
                if not v:
                    break
                i, op = rng.randrange(len(v)), rng.choice("dsiw")
                if op == "d":
                    v.pop(i)
                elif op == "s":
                    v[i] = rng.choice(["the", "and", "ni", "mo", "wa", "x"])
                elif op == "i":
                    v.insert(i, rng.choice(words))
                else:
                    j = rng.randrange(len(v))
                    v[i], v[j] = v[j], v[i]
            pairs.append((ref, " ".join(v)))
    return [{"ref": r, "hyp": h} for r, h in pairs]


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_page_scoring_matches_the_validator(tmp_path):
    pairs = _pairs()
    assert len(pairs) > 100
    (tmp_path / "pairs.json").write_text(json.dumps(pairs, ensure_ascii=False), encoding="utf-8")
    script = (
        f"const S = require({json.dumps(str(JS))});"
        "const fs = require('fs');"
        f"const pairs = JSON.parse(fs.readFileSync({json.dumps(str(tmp_path / 'pairs.json'))}, 'utf8'));"
        "process.stdout.write(JSON.stringify(pairs.map(p => { const s = S.score(p.ref, p.hyp);"
        " return { hits: s.hits, tokens: s.tokens, langs: s.langs, reward: s.reward }; })));"
    )
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    for p, js in zip(pairs, out):
        py = score(p["ref"], p["hyp"])
        assert js["tokens"] == list(py.reference_tokens)
        assert js["langs"] == list(py.reference_langs)
        assert js["hits"] == list(py.hits), p
        assert abs(js["reward"] - py.reward) < 1e-9
