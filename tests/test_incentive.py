import pytest

from ohun.incentive import TIMEOUT_SECONDS, Answer, MovingScores, copy_groups, round_rewards


def test_clones_split_one_reward():
    answers = [Answer(1, "ẹ ku àárọ̀", 1.0), Answer(2, "Ẹ ku àárọ̀!", 1.0), Answer(3, "e ku aaro", 1.0)]
    out = round_rewards(answers, {1: 0.9, 2: 0.9, 3: 0.4})
    assert out[1] == pytest.approx(0.45)
    assert out[2] == pytest.approx(0.45)
    assert out[3] == pytest.approx(0.4)


def test_late_missing_and_empty_answers_score_zero():
    answers = [
        Answer(1, "good", TIMEOUT_SECONDS + 0.1),
        Answer(2, None, 0.5),
        Answer(3, "   ", 0.5),
    ]
    assert round_rewards(answers, {1: 1.0, 2: 1.0, 3: 1.0}) == {1: 0.0, 2: 0.0, 3: 0.0}


def test_one_lucky_round_moves_weights_slowly():
    m = MovingScores(alpha=0.1)
    for _ in range(20):
        m.update({1: 0.8, 2: 0.2})
    m.update({1: 0.0, 2: 1.0})
    w = m.weights()
    assert w[1] > w[2]


def test_forgotten_uid_restarts_from_zero():
    m = MovingScores()
    m.update({5: 1.0})
    m.forget(5)
    assert m.weights() == {}


def test_A07_restarted_validator_resumes_scores(tmp_path):
    m = MovingScores()
    m.update({1: 0.9, 2: 0.1})
    m.save(tmp_path / "s.json", {1: "hk1", 2: "hk2"})
    back = MovingScores.load(tmp_path / "s.json", {1: "hk1", 2: "hk2"})
    assert back.weights() == m.weights()


def test_A07_saved_score_is_dropped_when_the_uid_changed_hotkey(tmp_path):
    m = MovingScores()
    m.update({1: 0.9, 2: 0.1})
    m.save(tmp_path / "s.json", {1: "hk1", 2: "hk2"})
    back = MovingScores.load(tmp_path / "s.json", {1: "hk1", 2: "someone-else"})
    assert set(back.values) == {1}


def test_missing_state_file_starts_empty(tmp_path):
    assert MovingScores.load(tmp_path / "none.json", {}).weights() == {}


def test_a_copy_with_one_word_changed_still_splits_the_reward():
    good = "àwọn ọmọ náà lọ sí ilé ìwé ní àárọ̀ yìí, they were happy to see their teacher again"
    copy = good.replace("happy", "glad")
    out = round_rewards([Answer(1, good, 1.0), Answer(2, copy, 1.0)], {1: 0.9, 2: 0.88})
    assert out[1] == pytest.approx(0.45) and out[2] == pytest.approx(0.44)


def test_different_answers_are_not_grouped():
    assert sorted(map(sorted, copy_groups({1: "ẹ ku àárọ̀ o", 2: "e ku aaro", 3: "good morning all"}))) == [[1], [2], [3]]


def test_copy_groups_are_transitive():
    a = "the meeting is at five ẹ jọ̀ọ́ ẹ má pẹ́ o, bring the documents with you please"
    b = a.replace("five", "six")
    c = b.replace("please", "pls")
    assert sorted(map(sorted, copy_groups({1: a, 2: b, 3: c}))) == [[1, 2, 3]]


def test_a_committed_batch_verifies_and_a_swapped_clip_does_not(tmp_path):
    from ohun.batches import commitment_text, item_for, new_batch, verify

    (tmp_path / "a.wav").write_bytes(b"audio-a"); (tmp_path / "b.wav").write_bytes(b"audio-b")
    batch = new_batch([item_for("a", str(tmp_path / "a.wav"), "ẹ ku àárọ̀"), item_for("b", str(tmp_path / "b.wav"), "good morning")])
    committed = commitment_text(batch)
    assert verify(batch, committed)
    swapped = {**batch, "items": [batch["items"][0], {**batch["items"][1], "reference_sha256": "0" * 64}]}
    assert not verify(swapped, committed)
    assert len(committed) <= 128
