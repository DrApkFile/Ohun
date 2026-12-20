"""After the chain container restarts, prove the subnet's state survived:
same netuid, same hotkeys on the same uids, weights still stored, served
endpoints still published. Appends evidence/restart_check.json."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import bittensor as bt


async def main(network: str = "local", evidence: str = "evidence/localnet_run.json") -> int:
    before = json.loads(Path(evidence).read_text(encoding="utf-8"))
    netuid = before["netuid"]
    expected = {m["uid"]: m["hotkey"] for m in before["miners"]}
    checks = []
    deadline = time.time() + 180
    while True:
        try:
            async with bt.Subtensor(network) as chain:
                mg = await chain.subnets.metagraph(netuid, commitments=False)
                validator = next(n for n in mg.neurons if n.validator_permit and n.hotkey not in expected.values())
                stored = await chain.query(("SubtensorModule", "Weights"), [netuid, validator.uid])
                break
        except Exception as exc:
            if time.time() > deadline:
                checks.append({"check": "chain reachable after restart", "ok": False, "detail": repr(exc)})
                return finish(checks)
            await asyncio.sleep(3)
    checks.append({"check": "chain reachable after restart", "ok": True, "detail": mg.block})
    checks.append({"check": "miners kept their uids", "ok": all(mg.neuron(u).hotkey == h for u, h in expected.items()),
                   "detail": {u: mg.neuron(u).hotkey for u in expected}})
    checks.append({"check": "endpoints still published", "ok": all(mg.neuron(u).axon for u in expected),
                   "detail": {u: mg.neuron(u).axon for u in expected}})
    checks.append({"check": "weights still stored", "ok": str(stored) == before.get("weights_on_chain"),
                   "detail": {"before": before.get("weights_on_chain"), "after": str(stored)}})
    return finish(checks)


def finish(checks: list[dict]) -> int:
    Path("evidence/restart_check.json").write_text(json.dumps(checks, indent=1, default=str))
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"], "" if c["ok"] else c["detail"])
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(*sys.argv[1:])))
