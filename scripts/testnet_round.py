"""Run Ohùn on a live network (testnet) from one machine: two miners with
real models serving on chain, the owner's validator scoring real clips over
signed requests, then weights submitted (commit-reveal on testnet).

  python scripts/testnet_round.py --netuid 753 --wallet-path ~/.bittensor/wallets \
      --manifest data_demo/manifest.jsonl --rounds 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import statistics
import threading
import time
from pathlib import Path

import bittensor as bt
import httpx
import numpy as np
import uvicorn

from ohun.incentive import MovingScores
from ohun.miner import build_app, load_transcriber
from ohun.validator import Miner, load_manifest, run_round


def primary_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]
    finally:
        s.close()


def serve(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError("miner did not start")


def rd(r) -> dict:
    return {"success": r.success, "message": r.message, "extrinsic_id": r.extrinsic_id}


async def main(a) -> int:
    ip = primary_ip() if a.ip == "auto" else a.ip
    owner = bt.Wallet(a.owner, "default", path=a.wallet_path)
    miners_spec = [(a.miner_a, a.model_a, 8091), (a.miner_b, a.model_b, 8092)]
    ev: dict = {"network": a.network, "netuid": a.netuid, "ip": ip, "started": time.time(), "steps": []}
    out = Path(a.evidence)
    out.parent.mkdir(parents=True, exist_ok=True)

    def step(name, ok, detail=None):
        ev["steps"].append({"step": name, "ok": ok, "detail": detail})
        print(("OK   " if ok else "FAIL ") + name, detail if not ok else "", flush=True)

    async with bt.Subtensor(a.network) as chain:
        mg0 = await chain.subnets.metagraph(a.netuid, commitments=False)
        allowed = {n.hotkey: bt.CRYPTO_SR25519 for n in mg0.neurons if n.validator_permit}
        allowed[mg0.owner_hotkey] = bt.CRYPTO_SR25519

        def trusted() -> dict[str, int]:
            return allowed

        servers, models = [], {}
        for name, model, port in miners_spec:
            w = bt.Wallet(name, "default", path=a.wallet_path)
            t0 = time.time()
            servers.append(serve(build_app(w.hotkey.ss58_address, load_transcriber(model), trusted), port))
            models[w.hotkey.ss58_address] = model
            step(f"miner {name} up with {model}", True, round(time.time() - t0, 1))
            r = await chain.execute(bt.ServeAxon(netuid=a.netuid, ip=ip, port=port), w)
            step(f"serve axon {name} {ip}:{port}", r.success or "rate" in (r.message or "").lower(), rd(r))

        miners: list[Miner] = []
        for _ in range(30):
            mg = await chain.subnets.metagraph(a.netuid, commitments=False)
            miners = [Miner(n.uid, n.hotkey, n.axon) for n in mg.neurons if n.hotkey in models and n.axon]
            if len(miners) == len(models):
                break
            await asyncio.sleep(12)
        step("miners published on chain", len(miners) == len(models), [m.endpoint for m in miners])
        ev["miners"] = [{"uid": m.uid, "hotkey": m.hotkey, "endpoint": m.endpoint, "model": models[m.hotkey]} for m in miners]

        clips = load_manifest(a.manifest)
        rng = np.random.default_rng(a.seed)
        order = rng.permutation(len(clips))[: a.rounds]
        rounds = []
        async with httpx.AsyncClient() as http:
            for i in order:
                rec = await run_round(http, owner, miners, clips[int(i)], rng)
                rec["block"] = (await chain.subnets.metagraph(a.netuid, commitments=False)).block
                rounds.append(rec)
                with out.with_suffix(".rounds.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print("round", rec["clip_id"], rec["final"], flush=True)
        ev["rounds"] = rounds
        ema = MovingScores()
        for r in rounds:
            ema.update(r["final"])
        ema.save(out.with_name("testnet_scores.json"), {m.uid: m.hotkey for m in miners})
        ev["mean_final_reward"] = {m.uid: statistics.fmean(r["final"][m.uid] for r in rounds) for m in miners}
        ev["weights"] = ema.weights()
        if ev["weights"]:
            r = await chain.execute(bt.SetWeights(netuid=a.netuid, weights=ev["weights"]), owner)
            step("set weights (commit-reveal)", r.success, rd(r))
            ev["set_weights"] = rd(r)
        for s in servers:
            s.should_exit = True
    ev["finished"] = time.time()
    out.write_text(json.dumps(ev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("SUMMARY", json.dumps({k: ev.get(k) for k in ("netuid", "miners", "mean_final_reward", "weights", "set_weights")}, default=str), flush=True)
    return 0 if all(s["ok"] for s in ev["steps"]) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", default="test")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--wallet-path", required=True)
    ap.add_argument("--owner", default="ohun-owner")
    ap.add_argument("--miner-a", default="ohun-miner-a")
    ap.add_argument("--miner-b", default="ohun-miner-b")
    ap.add_argument("--model-a", default="base")
    ap.add_argument("--model-b", default="hf:oluwagbotty/whisper-small-yoruba")
    ap.add_argument("--manifest", default="data_demo/manifest.jsonl")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--ip", default="auto")
    ap.add_argument("--evidence", default="evidence/testnet_run.json")
    raise SystemExit(asyncio.run(main(ap.parse_args())))
