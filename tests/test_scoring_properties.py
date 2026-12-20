"""Property tests: invariants of the score over generated transcripts."""

from hypothesis import given, settings
from hypothesis import strategies as st

from ohun.incentive import Answer, round_rewards
from ohun.scoring import score

YORUBA = ["ọ̀la", "ẹ jọ̀ọ́", "ní", "àárọ̀", "ṣé", "dáadáa", "oga", "ẹ̀kọ́"]
ENGLISH = ["send", "the", "money", "tomorrow", "please", "market", "bus", "call"]
words = st.sampled_from(YORUBA + ENGLISH)
sentences = st.lists(words, min_size=1, max_size=12).map(" ".join)


@settings(max_examples=200, deadline=None)
@given(sentences, sentences)
def test_reward_always_in_unit_interval(ref, hyp):
    s = score(ref, hyp)
    assert 0.0 <= s.reward <= 1.0
    assert 0.0 <= s.other_error <= 1.0 and 0.0 <= s.english_error <= 1.0


@settings(max_examples=200, deadline=None)
@given(sentences)
def test_exact_transcript_always_scores_one(ref):
    assert score(ref, ref).reward == 1.0


@settings(max_examples=200, deadline=None)
@given(sentences)
def test_dropping_non_english_words_never_helps(ref):
    english_only = " ".join(w for w in ref.split() if w in ENGLISH)
    assert score(ref, english_only).reward <= score(ref, ref).reward


@settings(max_examples=100, deadline=None)
@given(st.integers(min_value=1, max_value=12), st.floats(min_value=0, max_value=1))
def test_k_clones_never_earn_more_together_than_one_honest_miner(k, r):
    answers = [Answer(uid, "same words", 1.0) for uid in range(k)]
    out = round_rewards(answers, {uid: r for uid in range(k)})
    assert abs(sum(out.values()) - r) < 1e-9
