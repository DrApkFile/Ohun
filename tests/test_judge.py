import json

from fastapi.testclient import TestClient

from ohun.judge import build_app

REF = "ẹ jọ̀ọ́ I go send the money ní ọ̀la"


def test_clips_endpoint_marks_yoruba_hits_for_baseline_and_best_miner(tmp_path):
    ev = tmp_path / "rounds.jsonl"
    ev.write_text(json.dumps({
        "clip_id": "c1", "reference": REF, "block": 10,
        "miners": [
            {"uid": 1, "transcript": REF, "final_reward": 1.0},
            {"uid": 2, "transcript": "I go send the money", "final_reward": 0.3},
        ],
    }, ensure_ascii=False) + "\n", encoding="utf-8")
    base = tmp_path / "baseline.json"
    base.write_text(json.dumps({"c1": {"model": "whisper-small", "transcript": "I go send the money"}}), encoding="utf-8")
    client = TestClient(build_app(ev, base, tmp_path))
    [clip] = client.get("/api/clips").json()
    assert clip["miner"]["uid"] == 1 and clip["miner"]["yoruba_error"] == 0.0
    assert clip["baseline"]["yoruba_error"] == 1.0
    yo = [h for h, l in zip(clip["baseline"]["hits"], clip["langs"]) if l == "yo"]
    assert yo and not any(yo)


def test_audio_route_refuses_paths_outside_the_clip_folder(tmp_path):
    client = TestClient(build_app(tmp_path / "x", tmp_path / "y", tmp_path / "clips"))
    assert client.get("/audio/..%2Fsecret.wav").status_code == 404


def test_page_loads_without_a_chain(tmp_path):
    client = TestClient(build_app(tmp_path / "x", tmp_path / "y", tmp_path))
    assert client.get("/").status_code == 200
    assert client.get("/api/metagraph").status_code == 503
