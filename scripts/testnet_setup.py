"""One-time owner setup for Ohùn on Bittensor testnet (or any network).

Steps, each recorded in evidence/testnet_setup.json and safe to re-run:
  1. show the subnet registration cost and the owner's balance
  2. register the subnet (skipped with --netuid if it already exists)
  3. start call (retried while the activation delay runs)
  4. hyperparameters: commit-reveal on, registration collateral share
  5. register the miner hotkeys (burned registration, MEV shield as the SDK requires)
  6. stake the owner hotkey, which runs the validator

Nothing here spends more than the chain's quoted prices; read the printed cost
before answering the prompt. Example:

  python scripts/testnet_setup.py --network test --owner ohun-owner/default \
      --miner ohun-miner-a/default --miner ohun-miner-b/default --stake 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import bittensor as bt


def rd(r) -> dict:
    return {"success": r.success, "message": r.message, "extrinsic_id": r.extrinsic_id,
            "error": str(r.error) if r.error else None}


async def run(args) -> int:
    log: list[dict] = []
    out = Path("evidence/testnet_setup.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    def note(step: str, ok: bool, detail) -> None:
        log.append({"time": time.time(), "step": step, "ok": ok, "detail": detail})
        out.write_text(json.dumps(log, indent=1, default=str))
        print(("OK   " if ok else "FAIL ") + step, detail)

    def wallet(spec: str) -> bt.Wallet:
        cold, _, hot = spec.partition("/")
        return bt.Wallet(cold, hot or "default", path=args.wallet_path) if args.wallet_path else bt.Wallet(spec)

    owner = wallet(args.owner)
    miners = [wallet(m) for m in args.miner]
    async with bt.Subtensor(args.network) as chain:
        cost = await chain.read("subnet_registration_cost")
        bal = await chain.balances.get(owner.coldkeypub.ss58_address)
        note("owner balance and subnet cost", True, {"balance": str(bal), "subnet_cost": str(cost)})

        netuid = args.netuid
        if netuid is None:
            if not args.yes and input(f"Register a subnet for {cost}? Type yes: ").strip() != "yes":
                note("register subnet", False, "not confirmed")
                return 1
            before = {s.netuid for s in await chain.subnets.all()}
            r = await chain.execute(bt.RegisterSubnet(hotkey_ss58=owner.hotkey.ss58_address), owner)
            note("register subnet", r.success, rd(r))
            if not r.success:
                return 1
            new = sorted({s.netuid for s in await chain.subnets.all()} - before)
            mine = [n for n in new if (await chain.subnets.metagraph(n, commitments=False)).owner_coldkey
                    == owner.coldkeypub.ss58_address]
            if len(mine) != 1:
                note("find new netuid", False, new)
                return 1
            netuid = mine[0]
        note("netuid", True, netuid)

        for attempt in range(args.start_retries):
            r = await chain.execute(bt.StartCall(netuid=netuid), owner)
            if r.success or "already" in (r.message or "").lower():
                note("start call", True, rd(r))
                break
            if attempt == args.start_retries - 1:
                note("start call", False, rd(r))
                print("The activation delay may still be running: re-run with --netuid", netuid)
                return 1
            await asyncio.sleep(args.retry_pause)

        for name, value in [("commit_reveal_weights_enabled", True),
                            ("collateral_lock_share", args.collateral_share)]:
            for attempt in range(40):  # owner calls are refused near the end of each tempo
                r = await chain.execute(bt.SetHyperparameter(netuid=netuid, name=name, value=value), owner)
                if r.success:
                    break
                await asyncio.sleep(args.retry_pause)
            note(f"set {name}={value}", r.success, rd(r))

        for w in miners:
            mg = await chain.subnets.metagraph(netuid, commitments=False)
            if mg.by_hotkey(w.hotkey.ss58_address):
                note(f"register miner {w.hotkey.ss58_address[:8]}", True, "already registered")
                continue
            r = await chain.execute(bt.BurnedRegister(netuid=netuid, hotkey_ss58=w.hotkey.ss58_address), w)
            note(f"register miner {w.hotkey.ss58_address[:8]}", r.success, rd(r))

        if args.stake > 0:
            r = await chain.execute(bt.AddStake(hotkey_ss58=owner.hotkey.ss58_address, netuid=netuid,
                                                amount_tao=args.stake), owner)
            note(f"stake owner validator {args.stake} TAO", r.success, rd(r))

        mg = await chain.subnets.metagraph(netuid, commitments=False)
        note("metagraph", True, [{"uid": n.uid, "hotkey": n.hotkey, "permit": n.validator_permit,
                                  "collateral_locked": str(n.collateral_locked)} for n in mg.neurons])
    print(f"\nSubnet ready: netuid {netuid}. Start miners and the validator with that netuid.")
    return 0 if all(e["ok"] for e in log) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="test")
    ap.add_argument("--owner", required=True, help="coldkey/hotkey of the subnet owner (runs the validator)")
    ap.add_argument("--miner", action="append", default=[], help="coldkey/hotkey of a miner (repeat)")
    ap.add_argument("--netuid", type=int, help="existing subnet; skips registration")
    ap.add_argument("--collateral-share", type=float, default=0.5)
    ap.add_argument("--stake", type=float, default=0.0, help="TAO to stake on the owner hotkey")
    ap.add_argument("--start-retries", type=int, default=60)
    ap.add_argument("--retry-pause", type=float, default=12.0)
    ap.add_argument("--yes", action="store_true", help="skip the cost confirmation prompt")
    ap.add_argument("--wallet-path", help="wallet directory (default: ~/.bittensor/wallets)")
    raise SystemExit(asyncio.run(run(ap.parse_args())))
