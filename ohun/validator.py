"""Validator: send each miner the same changed clip, score, set weights.

One round: pick a held-out clip, perturb it once, send the identical bytes to
every served miner with a signed request, score each transcript on the
Yoruba words, apply the incentive rules, and append an evidence record. Every
``rounds_per_weight`` rounds the moving scores go on chain.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import bittensor as bt
import httpx
import numpy as np

from .audio import Perturbation, load_wave, perturb, to_wav_b64
from .incentive import TIMEOUT_SECONDS, Answer, MovingScores, round_rewards
from .protocol import TRANSCRIBE_PATH, TranscribeReply, TranscribeRequest
from .scoring import score


@dataclass(frozen=True)
class Clip:
    clip_id: str
    audio_path: str
    reference: str
    langs: list[str] | None = None
    pair: str = "en-yo"


@dataclass(frozen=True)
class Miner:
    uid: int
    hotkey: str
    endpoint: str  # "ip:port"


def load_manifest(path: str) -> list[Clip]:
    clips = []
    base = Path(path).parent
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        clips.append(
            Clip(row["id"], str(base / row["audio"]), row["reference"], row.get("langs"), row.get("pair", "en-yo"))
        )
    if not clips:
        raise ValueError("manifest has no clips")
    return clips


async def ask(
    http: httpx.AsyncClient, signer, miner: Miner, body: bytes
) -> tuple[str | None, float]:
    headers = bt.http_auth.sign(
        signer, method="POST", path=TRANSCRIBE_PATH, body=body, receiver_ss58=miner.hotkey
    )
    headers["content-type"] = "application/json"
    start = time.monotonic()
    try:
        r = await http.post(
            f"http://{miner.endpoint}{TRANSCRIBE_PATH}",
            content=body,
            headers=headers,
            timeout=TIMEOUT_SECONDS,
        )
        r.raise_for_status()
        reply = TranscribeReply.model_validate_json(r.content)
        return reply.transcript, time.monotonic() - start
    except (httpx.HTTPError, ValueError):
        return None, time.monotonic() - start


async def run_round(
    http: httpx.AsyncClient,
    signer,
    miners: list[Miner],
    clip: Clip,
    rng: np.random.Generator,
) -> dict:
    p = Perturbation.draw(rng)
    wave = perturb(load_wave(clip.audio_path), p, rng)
    request = TranscribeRequest(
        request_id=secrets.token_hex(8), audio_wav_b64=to_wav_b64(wave), pair=clip.pair
    )
    body = request.model_dump_json().encode()
    results = await asyncio.gather(*(ask(http, signer, m, body) for m in miners))
    answers, raw = [], {}
    per_miner = []
    for m, (text, seconds) in zip(miners, results):
        answers.append(Answer(m.uid, text, seconds))
        s = score(clip.reference, text or "", clip.langs, clip.pair) if text is not None else None
        raw[m.uid] = s.reward if s else 0.0
        per_miner.append(
            {
                "uid": m.uid,
                "hotkey": m.hotkey,
                "seconds": round(seconds, 3),
                "transcript": text,
                "reward": s.reward if s else 0.0,
                "other_error": s.other_error if s else None,
                "english_error": s.english_error if s else None,
                "wer": s.wer if s else None,
                "hits": list(s.hits) if s else None,
            }
        )
    final = round_rewards(answers, raw)
    for row in per_miner:
        row["final_reward"] = final[row["uid"]]
    return {
        "time": time.time(),
        "clip_id": clip.clip_id,
        "pair": clip.pair,
        "reference": clip.reference,
        "perturbation": asdict(p),
        "miners": per_miner,
        "final": final,
    }


async def serve(args: argparse.Namespace) -> None:  # pragma: no cover - needs a chain
    wallet = bt.Wallet(args.wallet)
    clips = load_manifest(args.manifest)
    rng = np.random.default_rng(secrets.randbits(64))
    state = Path(args.state)
    evidence = Path(args.evidence)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    seen_hotkeys: dict[int, str] = {}
    async with bt.Subtensor(args.network) as chain, httpx.AsyncClient() as http:
        signer = await bt.http_auth.prepare_signer(wallet, client=chain)
        first = await chain.subnets.metagraph(args.netuid, commitments=False)
        scores = MovingScores.load(state, {n.uid: n.hotkey for n in first.neurons})
        rounds = 0
        while True:
            mg = await chain.subnets.metagraph(args.netuid, commitments=False)
            miners = []
            for n in mg.neurons:
                if seen_hotkeys.get(n.uid) not in (None, n.hotkey):
                    scores.forget(n.uid)
                seen_hotkeys[n.uid] = n.hotkey
                if n.axon and n.hotkey != wallet.hotkey.ss58_address:
                    miners.append(Miner(n.uid, n.hotkey, n.axon))
            if miners:
                clip = clips[int(rng.integers(len(clips)))]
                record = await run_round(http, signer, miners, clip, rng)
                record["block"] = mg.block
                scores.update(record["final"])
                with evidence.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                scores.save(state, seen_hotkeys)
                rounds += 1
                if rounds % args.rounds_per_weight == 0 and scores.weights():
                    result = await chain.execute(
                        bt.SetWeights(netuid=args.netuid, weights=scores.weights()), wallet
                    )
                    print("set weights:", result)
            await asyncio.sleep(args.pause)


def main() -> None:  # pragma: no cover
    ap = argparse.ArgumentParser(description="Run an Ohùn validator")
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="test")
    ap.add_argument("--wallet", required=True, help="coldkey/hotkey")
    ap.add_argument("--manifest", required=True, help="held-out clips, JSONL")
    ap.add_argument("--evidence", default="evidence/rounds.jsonl")
    ap.add_argument("--state", default="evidence/scores.json", help="moving scores, kept across restarts")
    ap.add_argument("--rounds-per-weight", type=int, default=10)
    ap.add_argument("--pause", type=float, default=12.0)
    asyncio.run(serve(ap.parse_args()))


if __name__ == "__main__":  # pragma: no cover
    main()
