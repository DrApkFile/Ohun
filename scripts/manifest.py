"""Fingerprint a run: git commit, chain image, dataset revision, SHA-256 of
every evidence file. Written next to the evidence as manifest.json."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ev = Path(sys.argv[1] if len(sys.argv) > 1 else "evidence")
files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ev.glob("*")) if p.name != "manifest.json"}
dataset = Path("data/dataset.json")
manifest = {
    "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
    "chain_image": os.environ.get("CHAIN_IMAGE"),
    "dataset": json.loads(dataset.read_text()) if dataset.exists() else None,
    "files_sha256": files,
}
(ev / "manifest.json").write_text(json.dumps(manifest, indent=1))
print(json.dumps(manifest, indent=1))
