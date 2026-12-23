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
import sys
import threading
import time
from pathlib import Path

import bittensor as bt
import httpx
import numpy as np
import uvicorn

from ohun.batches import CHANNEL, commitment_text, item_for, new_batch, verify
from ohun.incentive import MovingScores
from ohun.miner import build_app, load_transcriber
from ohun.validator import Miner, load_manifest, run_round

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adversaries  # noqa: E402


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
    miners_spec = []
    for i, spec in enumerate(a.miner or [f"{a.miner_a}/default={a.model_a}", f"{a.miner_b}/default={a.model_b}"]):
        who, _, model = spec.partition("=")
        cold, _, hot = who.partition("/")
        miners_spec.append((cold, hot or "default", model, 8091 + i))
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

        servers, models, shared = [], {}, {}
        for cold, hot, model, port in miners_spec:
            name = f"{cold}/{hot}"
            w = bt.Wallet(cold, hot, path=a.wallet_path)
            t0 = time.time()
            if model.split(":")[0] in ("english", "replay", "clone"):
                tr = adversaries.load(model, a.manifest, shared)
            else:
                tr = load_transcriber(model)
            shared[name] = tr
            servers.append(serve(build_app(w.hotkey.ss58_address, tr, trusted), port))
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
        deadline = time.time() + a.hours * 3600 if a.hours else None
        timeline = out.with_suffix(".timeline.jsonl")
        ema, rounds, batches, weight_sets = MovingScores(), [], [], []
        last_weights = time.time()

        async def snapshot(tag: str) -> None:
            # Incentive and each miner's deposit, read from the chain.
            mg = await chain.subnets.metagraph(a.netuid, commitments=False)
            row = {"time": time.time(), "block": mg.block, "tag": tag, "miners": []}
            for m in miners:
                n = next((x for x in mg.neurons if x.hotkey == m.hotkey), None)
                c = await chain.collateral.miner_collateral(a.netuid, m.hotkey)
                row["miners"].append({"uid": m.uid, "incentive": float(getattr(n, "incentive", 0) or 0),
                                      "locked_alpha": str(c["locked_alpha"]) if c else None,
                                      "earned_alpha": str(c["earned_alpha"]) if c else None})
            with timeline.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print("SNAPSHOT", json.dumps(row), flush=True)

        if deadline:
            await snapshot("start")
        async with httpx.AsyncClient() as http:
            while True:
                order = rng.permutation(len(clips))[: a.rounds]
                # Commit to this batch on chain before any miner hears a clip.
                batch = new_batch([item_for(clips[int(i)].clip_id, clips[int(i)].audio_path, clips[int(i)].reference) for i in order])
                r = await chain.execute(bt.SetChannelCommitment(netuid=a.netuid, channel=CHANNEL, data=commitment_text(batch), max_burn_tao=0), owner)
                step("commit clip batch on chain", r.success, rd(r))
                cm = await chain.read("channel_commitment", netuid=a.netuid, channel=CHANNEL, hotkey_ss58=owner.hotkey.ss58_address)
                b = {**batch, "commit": rd(r), "commit_block": getattr(cm, "block", None), "verified": verify(batch, getattr(cm, "data", None))}
                step("batch commitment reads back and verifies", b["verified"], getattr(cm, "data", None))
                batches.append(b if not deadline else {k: b[k] for k in ("digest", "commit", "commit_block", "verified")})
                for i in order:
                    rec = await run_round(http, owner, miners, clips[int(i)], rng)
                    rec["block"] = (await chain.subnets.metagraph(a.netuid, commitments=False)).block
                    ema.update(rec["final"])
                    rounds.append(rec if not deadline else {"clip_id": rec["clip_id"], "final": rec["final"], "block": rec["block"]})
                    with out.with_suffix(".rounds.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    print("round", rec["clip_id"], rec["final"], flush=True)
                if not deadline:
                    break
                if time.time() - last_weights >= a.weights_every or time.time() >= deadline:
                    w = ema.weights()
                    if w:
                        r = await chain.execute(bt.SetWeights(netuid=a.netuid, weights=w), owner)
                        step("set weights (commit-reveal)", r.success, rd(r))
                        weight_sets.append({"time": time.time(), "weights": w, "result": rd(r)})
                    last_weights = time.time()
                    await snapshot("after weights")
                    ev.update(rounds_done=len(rounds), batches=batches, weight_sets=weight_sets)
                    out.write_text(json.dumps(ev, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
                if time.time() >= deadline:
                    break
        ev["batch"] = batches[0]
        ev["rounds"] = rounds
        ema.save(out.with_name("testnet_scores.json"), {m.uid: m.hotkey for m in miners})
        ev["replay_lookups"] = {n: {"lookups": t.lookups, "hits": t.hits} for n, t in shared.items() if isinstance(t, adversaries.Replay)}
        ev["mean_final_reward"] = {m.uid: statistics.fmean(r["final"][m.uid] for r in rounds) for m in miners}
        ev["weights"] = ema.weights()
        if ev["weights"] and not deadline:
            r = await chain.execute(bt.SetWeights(netuid=a.netuid, weights=ev["weights"]), owner)
            step("set weights (commit-reveal)", r.success, rd(r))
            ev["set_weights"] = rd(r)
        if deadline:
            ev.update(batches=batches, weight_sets=weight_sets, set_weights=weight_sets[-1]["result"] if weight_sets else None)
            await snapshot("end")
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
    ap.add_argument("--rounds", type=int, default=10, help="clips per committed batch")
    ap.add_argument("--hours", type=float, default=0, help="keep running batches this long (0 = one batch)")
    ap.add_argument("--weights-every", type=float, default=1800, help="seconds between weight commits in a long run")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--ip", default="auto")
    ap.add_argument("--evidence", default="evidence/testnet_run.json")
    ap.add_argument("--miner", action="append", help="coldkey/hotkey=model; model may be english, replay or clone:<coldkey/hotkey>")
    raise SystemExit(asyncio.run(main(ap.parse_args())))
