#!/usr/bin/env bash
# One command: unit and adversarial tests, then the full localnet run if a
# local chain is up, then a fingerprinted manifest of the evidence.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p evidence
python -m pytest -q tests | tee evidence/tests.txt
if python - <<'PY'
import socket, sys
s = socket.socket(); s.settimeout(1)
import os, urllib.parse
u = urllib.parse.urlparse(os.environ.get("BT_CHAIN_ENDPOINT", "ws://127.0.0.1:9944"))
sys.exit(0 if s.connect_ex((u.hostname, u.port or 9944)) == 0 else 1)
PY
then
  [ -f data/manifest.jsonl ] || python scripts/fetch_clips.py --limit 12
  python scripts/localnet_e2e.py ${OHUN_E2E_ARGS:-}
else
  echo "No local chain on 127.0.0.1:9944; skipped the localnet run." | tee evidence/localnet_skipped.txt
fi
python scripts/manifest.py evidence
