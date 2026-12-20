import pytest

from ohun.incentive import TIMEOUT_SECONDS, Answer, MovingScores, round_rewards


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
