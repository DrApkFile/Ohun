import pytest

from ohun.scoring import normalise, score, tag_token

REF = "Ẹ jọ̀ọ́ oga, I go send the money ní ọ̀la"


def test_tone_marked_and_subdotted_words_are_tagged_yoruba():
    assert tag_token("ọ̀la") == "yo"
    assert tag_token("jọ̀ọ́") == "yo"
    assert tag_token("oga") == "yo"
    assert tag_token("money") == "en"


def test_perfect_transcript_earns_full_reward():
    s = score(REF, REF)
    assert s.reward == 1.0 and s.wer == 0.0


def test_dropping_every_yoruba_word_costs_more_than_wer_suggests():
    english_only = "I go send the money"
    s = score(REF, english_only)
    assert s.yoruba_error == 1.0
    assert s.english_error == 0.0
    assert s.reward == pytest.approx(0.3)
    assert s.wer < 0.6  # plain WER makes this look half right


def test_yoruba_without_tone_marks_counts_as_wrong():
    s = score("ó dá", "o da")
    assert s.yoruba_error == 1.0


def test_empty_and_oversized_hypotheses_score_zero_hits():
    assert score(REF, "").reward == 0.0
    assert score(REF, "x" * 5000).reward == 0.0


def test_supplied_language_tags_override_the_rule():
    s = score("bus stop", "bus", reference_langs=["yo", "en"])
    assert s.yoruba_error == 0.0 and s.english_error == 1.0


def test_mismatched_tags_are_rejected():
    with pytest.raises(ValueError):
        score("a b", "a b", reference_langs=["en"])


def test_normalise_keeps_tone_marks_and_drops_punctuation():
    assert normalise("Ọ̀LÁ, ọ̀la!") == normalise("ọ̀lá ọ̀la")


def test_unknown_language_pair_is_rejected():
    with pytest.raises(ValueError):
        score("hello", "hello", pair="en-xx")


def test_pair_is_recorded_on_the_score():
    assert score(REF, REF).pair == "en-yo"
