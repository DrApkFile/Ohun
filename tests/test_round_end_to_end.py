"""A full validator round against real miner apps over HTTP with real
btauth/1 signatures. Only the speech model is replaced, by fixed transcripts,
because no model weights are available in the test environment."""

import json

import httpx
import numpy as np
import pytest
from bittensor.keyfiles import Keypair

import bittensor as bt
from ohun.audio import SAMPLE_RATE
from ohun.miner import build_app
from ohun.validator import Clip, Miner, run_round

REFERENCE = "ẹ jọ̀ọ́ I go send the money ní ọ̀la"


class FixedTranscriber:
    def __init__(self, text):
        self.text = text

    def transcribe(self, wave, pair):
        assert pair == "en-yo"
        assert wave.size > SAMPLE_RATE // 2
        return self.text


@pytest.fixture
def clip(tmp_path):
    import soundfile as sf

    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    path = tmp_path / "c.wav"
    sf.write(path, (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), SAMPLE_RATE)
    return Clip("c1", str(path), REFERENCE)


def mount(apps):
    async def router(scope, receive, send):
        host = dict(scope["headers"])[b"host"].decode()
        await apps[host](scope, receive, send)

    return httpx.AsyncClient(transport=httpx.ASGITransport(app=router))


async def test_round_scores_yoruba_words_and_splits_clones(clip):
    validator = Keypair.create_from_uri("//Alice")
    trusted = {validator.ss58_address: bt.CRYPTO_SR25519}
    keys = {uid: Keypair.create_from_uri(f"//Miner{uid}") for uid in (1, 2, 3, 4)}
    texts = {
        1: REFERENCE,  # gets the Yoruba right
        2: "I go send the money",  # drops every Yoruba word
        3: "e jo I go send the money ni ola",  # Yoruba without tone marks
        4: "I go send the money",  # clone of miner 2
    }
    apps, miners = {}, []
    for uid, kp in keys.items():
        host = f"10.0.0.{uid}:8091"
        apps[host] = build_app(kp.ss58_address, FixedTranscriber(texts[uid]), lambda: trusted)
        miners.append(Miner(uid, kp.ss58_address, host))
    async with mount(apps) as http:
        record = await run_round(http, validator, miners, clip, np.random.default_rng(0))
    final = record["final"]
    assert final[1] == 1.0
    assert final[2] == pytest.approx(0.15) and final[4] == pytest.approx(0.15)
    assert final[3] < final[1]
    json.dumps(record, ensure_ascii=False)


async def test_miner_refuses_a_caller_without_a_validator_permit(clip):
    outsider = Keypair.create_from_uri("//Outsider")
    miner_kp = Keypair.create_from_uri("//Miner9")
    app = build_app(miner_kp.ss58_address, FixedTranscriber(REFERENCE), lambda: {})
    async with mount({"m:1": app}) as http:
        record = await run_round(http, outsider, [Miner(9, miner_kp.ss58_address, "m:1")], clip, np.random.default_rng(1))
    assert record["miners"][0]["transcript"] is None
    assert record["final"][9] == 0.0


async def test_signature_for_another_miner_is_rejected(clip):
    validator = Keypair.create_from_uri("//Alice")
    trusted = {validator.ss58_address: bt.CRYPTO_SR25519}
    real = Keypair.create_from_uri("//Miner1")
    other = Keypair.create_from_uri("//Miner2")
    app = build_app(real.ss58_address, FixedTranscriber(REFERENCE), lambda: trusted)
    # The validator signs for `other`, but the request lands on `real`.
    async with mount({"m:1": app}) as http:
        record = await run_round(http, validator, [Miner(1, other.ss58_address, "m:1")], clip, np.random.default_rng(2))
    assert record["miners"][0]["transcript"] is None
