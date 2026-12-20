"""Full Ohùn run on a local Bittensor chain, with real speech models.

Creates a subnet, registers one validator and two miners, serves the miners'
endpoints on chain, runs validator rounds on real clips with real Whisper
models, submits weights, waits for an epoch and reads back what the chain
recorded. Writes evidence/localnet_run.json. Exits non-zero if any gate fails.

Needs: a local chain on ws://127.0.0.1:9944 (ghcr.io/raofoundation/
subtensor-localnet:devnet), data/manifest.jsonl (scripts/fetch_clips.py), and
faster-whisper with network access to fetch model weights.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import bittensor as bt
import httpx
import numpy as np
import uvicorn
from bittensor.keyfiles import Keypair

from ohun.miner import build_app, load_transcriber
from ohun.incentive import MovingScores
from ohun.validator import Miner, load_manifest, run_round


@dataclass
class DevWallet:
    """Wallet-shaped holder of dev keypairs (matches bt.KeyedWallet)."""

    coldkey: Keypair
    hotkey: Keypair

    @property
    def coldkeypub(self) -> Keypair:
        return self.coldkey


def dev_wallet(name: str) -> DevWallet:
    return DevWallet(Keypair.create_from_uri(f"//Ohun{name}Cold"), Keypair.create_from_uri(f"//Ohun{name}Hot"))


class Gates:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def record(self, name: str, ok: bool, detail) -> bool:
        self.items.append({"gate": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name, detail if not ok else "")
        return ok


def result_dict(r) -> dict:
    return {"success": r.success, "message": r.message, "extrinsic_id": r.extrinsic_id,
            "error": str(r.error) if r.error else None}


async def execute(chain, intent, wallet, gates: Gates, name: str, retries: int = 1, pause: float = 3.0, **kw):
    last = None
    for _ in range(retries):
        last = await chain.execute(intent, wallet, **kw)
        if last.success:
            break
        await asyncio.sleep(pause)
    gates.record(name, last.success, result_dict(last))
    return last


def serve_miner(app, port: int) -> uvicorn.Server:
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            return server
        time.sleep(0.1)
    raise RuntimeError(f"miner on port {port} did not start")


def primary_ip() -> str:
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # no packet is sent; picks the outbound interface
        return s.getsockname()[0]
    finally:
        s.close()


async def main(args) -> int:
    gates = Gates()
    if args.axon_ip == "auto":
        args.axon_ip = primary_ip()
    evidence: dict = {"started": time.time(), "network": args.network, "axon_ip": args.axon_ip}
    alice = Keypair.create_from_uri("//Alice")
    owner = dev_wallet("Owner")
    # The subnet owner runs the validator: its hotkey is registered with the
    # subnet and gains stake every tempo, so it holds the stake majority Yuma needs.
    validator = owner
    miners_w = {name: dev_wallet(name) for name in ("MinerA", "MinerB")}
    models = {"MinerA": args.model_a, "MinerB": args.model_b}

    async with bt.Subtensor(args.network) as chain:
        evidence["spec_version"] = await chain.spec_version()
        for w, amount in [(owner, 25000)] + [(w, 200) for w in miners_w.values()]:
            await execute(chain, bt.Transfer(dest_ss58=w.coldkey.ss58_address, amount_tao=amount), alice,
                          gates, f"fund {w.coldkey.ss58_address[:8]}")

        before = {s.netuid for s in await chain.subnets.all()}
        await execute(chain, bt.RegisterSubnet(hotkey_ss58=owner.hotkey.ss58_address), owner, gates, "register subnet")
        new = sorted({s.netuid for s in await chain.subnets.all()} - before)
        if not gates.record("new netuid found", len(new) == 1, new):
            return finish(gates, evidence, args)
        netuid = new[0]
        evidence["netuid"] = netuid

        await execute(chain, bt.StartCall(netuid=netuid), owner, gates, "start call", retries=40, pause=3)
        # Local run only: weights in the clear so they can be read back at once,
        # a short tempo so an epoch passes inside CI, and registration
        # collateral on so each miner hotkey locks stake (the anti-clone bond).
        params = [("commit_reveal_weights_enabled", False), ("tempo", 360),
                  ("collateral_lock_share", args.collateral_share)]
        if args.register == "pow":
            params += [("network_pow_registration_allowed", True), ("max_difficulty", args.pow_difficulty)]
        for name, value in params:
            # Owner admin calls are refused in the protected window at the end
            # of each tempo, so retry until the window has passed.
            try:
                r = await execute(chain, bt.SetHyperparameter(netuid=netuid, name=name, value=value), owner,
                                  gates, f"set {name}", retries=40, pause=6)
                evidence.setdefault("hyperparameters", {})[name] = {"value": value, **result_dict(r)}
            except Exception as exc:
                gates.record(f"set {name}", False, repr(exc))

        for label, w in list(miners_w.items()):
            # Burned registration must go through the MEV shield (runtime rule);
            # the SDK default handles it. See the 12-second-block note in CI.
            if args.register == "burn":
                await execute(chain, bt.BurnedRegister(netuid=netuid, hotkey_ss58=w.hotkey.ss58_address), w,
                              gates, f"register {label}", retries=5, shielded=args.shielded)
            else:
                # Proof-of-work registration: fee-free, no burn, so no collateral
                # is locked; used where shielded burn registration can't land.
                # A proof binds a recent block; a slow submit goes stale, so mine
                # afresh and retry rather than resubmitting the same proof.
                attempts = []
                for _ in range(4):
                    try:
                        intent = await chain.mine_pow_registration(
                            netuid, w.hotkey.ss58_address, w.coldkey.ss58_address, max_seconds=240)
                        r = await chain.execute(intent, w, shielded=False)
                        attempts.append(result_dict(r))
                        if r.success:
                            break
                    except Exception as exc:
                        attempts.append(repr(exc))
                gates.record(f"register {label} (pow)", isinstance(attempts[-1], dict) and attempts[-1]["success"], attempts)
        mg0 = await chain.subnets.metagraph(netuid, commitments=False)
        evidence["collateral_after_registration"] = {
            n.uid: {"hotkey": n.hotkey, "locked": str(n.collateral_locked), "min": str(n.collateral_min)}
            for n in mg0.neurons
        }
        await execute(chain, bt.AddStake(hotkey_ss58=validator.hotkey.ss58_address, netuid=netuid, amount_tao=args.validator_stake,
                                  slippage_protection=False),
                      validator, gates, "stake validator", retries=3)

        # Miners: real models, real HTTP servers, endpoints published on chain.
        trusted_cache: dict = {"at": 0.0, "map": {}}

        def trusted() -> dict[str, int]:
            if time.time() - trusted_cache["at"] > 3:
                mg = bt.Subtensor(args.network).subnets.metagraph(netuid, commitments=False)
                trusted_cache["map"] = {n.hotkey: bt.CRYPTO_SR25519 for n in mg.neurons if n.validator_permit}
                trusted_cache["at"] = time.time()
            return trusted_cache["map"]

        servers = []
        transcribers = {}
        for i, (name, w) in enumerate(miners_w.items()):
            port = 8091 + i
            t0 = time.time()
            transcriber = transcribers[name] = load_transcriber(models[name])
            evidence.setdefault("model_load_seconds", {})[name] = round(time.time() - t0, 1)
            servers.append(serve_miner(build_app(w.hotkey.ss58_address, transcriber, trusted), port))
            await execute(chain, bt.ServeAxon(netuid=netuid, ip=args.axon_ip, port=port), w,
                          gates, f"serve axon {name}", retries=3)

        # Wait until the validator holds a permit and the miners show endpoints.
        mg = None
        for _ in range(60):
            mg = await chain.subnets.metagraph(netuid, commitments=False)
            v = mg.by_hotkey(validator.hotkey.ss58_address)
            served = [n for n in mg.neurons if n.axon and n.hotkey != validator.hotkey.ss58_address]
            if v and v.validator_permit and len(served) == len(miners_w):
                break
            await asyncio.sleep(2)
        v = mg.by_hotkey(validator.hotkey.ss58_address)
        gates.record("validator permit", bool(v and v.validator_permit), None)
        miners = [Miner(n.uid, n.hotkey, n.axon) for n in mg.neurons
                  if n.axon and n.hotkey != validator.hotkey.ss58_address]
        gates.record("miners served on chain", len(miners) == len(miners_w), [m.endpoint for m in miners])
        evidence["miners"] = [{"uid": m.uid, "hotkey": m.hotkey, "endpoint": m.endpoint,
                               "model": models[[k for k, w in miners_w.items() if w.hotkey.ss58_address == m.hotkey][0]]}
                              for m in miners]

        # Validator rounds on real clips.
        clips = load_manifest(args.manifest)
        rng = np.random.default_rng(args.seed)
        rounds = []
        async with httpx.AsyncClient() as http:
            for i in range(args.rounds):
                clip = clips[i % len(clips)]
                rounds.append(await run_round(http, validator, miners, clip, rng))
            # Restart checks for our own processes. (The local chain image
            # starts a fresh chain on restart, so chain persistence is probed
            # separately in CI and recorded, not assumed.)
            ema = MovingScores()
            for r in rounds:
                ema.update(r["final"])
            hotkeys = {m.uid: m.hotkey for m in miners}
            state_file = Path(args.evidence).with_name("scores.json")
            state_file.parent.mkdir(parents=True, exist_ok=True)
            ema.save(state_file, hotkeys)
            resumed = MovingScores.load(state_file, hotkeys)
            gates.record("validator resumes scores after restart", resumed.weights() == ema.weights(),
                         {"before": ema.weights(), "after": resumed.weights()})
            first = miners[0]
            name0 = [k for k, w in miners_w.items() if w.hotkey.ss58_address == first.hotkey][0]
            idx = list(miners_w).index(name0)
            servers[idx].should_exit = True
            for _ in range(100):
                if not servers[idx].started or servers[idx].should_exit:
                    break
                await asyncio.sleep(0.1)
            await asyncio.sleep(1.5)
            down = await run_round(http, validator, [first], clips[0], rng)
            servers[idx] = serve_miner(build_app(first.hotkey, transcribers[name0], trusted), 8091 + idx)
            up = await run_round(http, validator, [first], clips[0], rng)
            gates.record("stopped miner scores zero, restarted miner answers again",
                         down["miners"][0]["transcript"] is None and up["miners"][0]["transcript"] is not None,
                         {"while_down": down["final"], "after_restart": up["final"]})
            evidence["restart_rounds"] = [down, up]
        answered = [m for r in rounds for m in r["miners"] if m["transcript"] is not None]
        # Every miner must answer signed requests; a late answer scoring zero
        # is the timeout rule working, so it is recorded, not failed.
        per = {m.uid: sum(1 for r in rounds for x in r["miners"] if x["uid"] == m.uid and x["transcript"] is not None)
               for m in miners}
        gates.record("miners answered signed requests", bool(miners) and all(per.values()),
                     f"answered per uid {per} of {args.rounds}")
        evidence["answers_per_uid"] = per
        evidence["rounds"] = rounds
        lat = {}
        for m in miners:
            secs = sorted(x["seconds"] for r in rounds for x in r["miners"] if x["uid"] == m.uid)
            lat[m.uid] = {"p50": statistics.median(secs), "p95": secs[min(len(secs) - 1, int(0.95 * len(secs)))]}
        evidence["latency_seconds"] = lat
        mean = {m.uid: statistics.fmean(r["final"][m.uid] for r in rounds) for m in miners}
        evidence["mean_final_reward"] = mean

        total = sum(mean.values())
        weights = {uid: val / total for uid, val in mean.items() if val > 0} if total > 0 else {}
        if gates.record("non-zero weights to submit", bool(weights), mean):
            r = await execute(chain, bt.SetWeights(netuid=netuid, weights=weights), validator,
                              gates, "set weights", retries=5)
            evidence["set_weights"] = result_dict(r)
            stored = await chain.query(("SubtensorModule", "Weights"), [netuid, v.uid])
            evidence["weights_on_chain"] = str(stored)
            gates.record("weights stored on chain", bool(stored), str(stored))
            if not args.wait_epoch:
                evidence["epoch"] = "not awaited in this run"
            else:
              try:
                # Weights set mid-tempo count at the next epoch boundary; Yuma
                # needs a full epoch with them in place, so watch several.
                history = []
                for _ in range(args.epochs):
                    ev_ = await chain.wait_for_epoch(netuid, timeout=args.epoch_timeout)
                    snap = await chain.subnets.metagraph(netuid, commitments=False)
                    history.append({"event": str(ev_), "block": snap.block,
                                    "incentive": {n.uid: n.incentive for n in snap.neurons},
                                    "dividends": {n.uid: n.dividends for n in snap.neurons},
                                    "emission": {n.uid: str(n.emission) for n in snap.neurons},
                                    "last_update": {n.uid: n.last_update for n in snap.neurons},
                                    "stake": {n.uid: str(n.total_stake) for n in snap.neurons},
                                    "permit": {n.uid: n.validator_permit for n in snap.neurons}})
                    print("epoch-detail", json.dumps(history[-1], default=str)[:1500])
                    print("epoch", history[-1]["block"], history[-1]["incentive"])
                    if any(snap.neuron(m.uid).incentive > 0 for m in miners):
                        break
                evidence["epochs"] = history
                emission = {}
                for item, params in [("SubnetEmissionEnabled", [netuid]), ("FirstEmissionBlockNumber", [netuid]),
                                     ("SubnetAlphaOutEmission", [netuid]), ("SubnetTaoInEmission", [netuid]),
                                     ("PendingServerEmission", [netuid]), ("PendingValidatorEmission", [netuid]),
                                     ("SubnetTAO", [netuid]), ("EmissionGateBar", None), ("StakeThreshold", None),
                                     ("EmissionBarRank", [netuid])]:
                    try:
                        emission[item] = str(await chain.query(("SubtensorModule", item), params))
                    except Exception as exc:
                        emission[item] = repr(exc)[:200]
                evidence["emission_state"] = emission
                print("EMISSION", json.dumps(emission))
                try:
                    evidence["subnet_state"] = str(await chain.subnets.state(netuid))[:2000]
                except Exception as exc:
                    evidence["subnet_state"] = repr(exc)
                after = await chain.subnets.metagraph(netuid, commitments=False)
                evidence["incentive_after_epoch"] = {n.uid: n.incentive for n in after.neurons}
                evidence["collateral_after_epoch"] = {n.uid: str(n.collateral_locked) for n in after.neurons}
                gates.record("miners earned incentive", any(after.neuron(m.uid).incentive > 0 for m in miners),
                             evidence["incentive_after_epoch"])
              except Exception as exc:  # recorded, never hidden
                gates.record("epoch observed", False, repr(exc))
        for s in servers:
            s.should_exit = True
    return finish(gates, evidence, args)


def finish(gates: Gates, evidence: dict, args) -> int:
    evidence["gates"] = gates.items
    evidence["finished"] = time.time()
    out = Path(args.evidence)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    # The artifact store is not reachable from every reviewer's machine, so the
    # key results also go to the job log.
    print("SUMMARY", json.dumps({k: evidence.get(k) for k in (
        "spec_version", "netuid", "axon_ip", "miners", "latency_seconds", "mean_final_reward",
        "weights_on_chain", "incentive_after_epoch", "collateral_after_registration",
        "collateral_after_epoch", "model_load_seconds", "epochs", "subnet_state")}, ensure_ascii=False, default=str))
    for r in evidence.get("rounds", [])[:3]:
        print("ROUND", json.dumps({"clip": r["clip_id"], "reference": r["reference"],
              "miners": [{k: m.get(k) for k in ("uid", "transcript", "other_error", "wer", "final_reward")}
                         for m in r["miners"]]}, ensure_ascii=False))
    failed = [g["gate"] for g in gates.items if not g["ok"]]
    print("FAILED GATES:" if failed else "ALL GATES PASSED", failed or "")
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--network", default="local")
    ap.add_argument("--manifest", default="data/manifest.jsonl")
    ap.add_argument("--evidence", default="evidence/localnet_run.json")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--model-a", default="base")
    ap.add_argument("--model-b", default="hf:oluwagbotty/whisper-small-yoruba")
    ap.add_argument("--axon-ip", default="auto",
                    help="IP the miners publish on chain; 'auto' = this host's primary address "
                         "(the chain rejects loopback addresses)")
    ap.add_argument("--epoch-timeout", type=float, default=5400)
    ap.add_argument("--wait-epoch", action="store_true")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--validator-stake", type=float, default=20000,
                    help="TAO staked to the validator. Yuma needs the weight-setting validators to hold a stake majority (the owner hotkey earns stake every tempo) and zeroes validators below the stake threshold")
    ap.add_argument("--register", choices=["burn", "pow"], default="burn")
    ap.add_argument("--pow-difficulty", type=int, default=10_000)
    ap.add_argument("--collateral-share", type=float, default=0.5)
    ap.add_argument("--shielded", action=argparse.BooleanOptionalAction, default=None)
    raise SystemExit(asyncio.run(main(ap.parse_args())))
