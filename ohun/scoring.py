"""Switch-aware scoring for mixed-language speech.

Aggregate word error rate hides the failure that matters: a model can get most
English words right and almost every word of the other language wrong and
still post a "reasonable" WER. So the reward is driven by the error on the
non-English reference tokens, with English-token error as a smaller second
term. Pure functions only: no network, no clock, no randomness.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import jiwer

from .pairs import ENGLISH, get_pair

# Preregistered constants (changing any of these starts a new, labelled run).
OTHER_WEIGHT = 0.7  # the non-English side of the pair
ENGLISH_WEIGHT = 0.3
MAX_TRANSCRIPT_CHARS = 4000


def normalise(text: str) -> str:
    """Lower-case, NFC, strip punctuation, collapse spaces. Keeps tone marks."""
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"[^\w\s'\u0300-\u036f]", " ", text)
    return " ".join(text.split())


def tag_token(token: str, pair: str = "en-yo") -> str:
    """Language code of one normalised reference token under a pair's tagger.

    Datasets that ship word-level language tags should pass them to
    :func:`score` instead of relying on the tagger.
    """
    return get_pair(pair).tag(token)


@dataclass(frozen=True)
class Score:
    pair: str
    reward: float  # in [0, 1], what the validator turns into weight
    other_error: float  # share of non-English reference tokens not matched exactly
    english_error: float
    wer: float  # plain WER, reported for comparison only
    other_tokens: int
    english_tokens: int
    hits: tuple[bool, ...]  # per reference token, for the judge page
    other_hits: tuple[bool, ...]
    reference_tokens: tuple[str, ...]
    reference_langs: tuple[str, ...]

    @property
    def yoruba_error(self) -> float:
        """Name used for the en-yo pair on the judge page."""
        return self.other_error


def score(
    reference: str,
    hypothesis: str,
    reference_langs: list[str] | None = None,
    pair: str = "en-yo",
) -> Score:
    """Score one transcript against one reference.

    A reference token counts as a hit only when the alignment marks it equal;
    substitutions and deletions are misses. Insertions do not touch per-token
    error but do raise WER. An over-long hypothesis scores zero.
    """
    spec = get_pair(pair)
    ref = normalise(reference)
    if not ref:
        raise ValueError("empty reference")
    ref_tokens = ref.split()
    if reference_langs is None:
        langs = [spec.tag(t) for t in ref_tokens]
    else:
        if len(reference_langs) != len(ref_tokens):
            raise ValueError("reference_langs length does not match reference")
        langs = [str(getattr(l, "value", l)) for l in reference_langs]

    hits = [False] * len(ref_tokens)
    wer = 1.0
    if len(hypothesis) <= MAX_TRANSCRIPT_CHARS:
        hyp = normalise(hypothesis)
        if hyp:
            out = jiwer.process_words(ref, hyp)
            for chunk in out.alignments[0]:
                if chunk.type == "equal":
                    for i in range(chunk.ref_start_idx, chunk.ref_end_idx):
                        hits[i] = True
            wer = float(out.wer)

    def error(lang: str) -> tuple[float, int]:
        idx = [i for i, l in enumerate(langs) if l == lang]
        if not idx:
            return 0.0, 0
        return 1.0 - sum(hits[i] for i in idx) / len(idx), len(idx)

    other_err, other_n = error(spec.other)
    en_err, en_n = error(ENGLISH)
    if other_n and en_n:
        penalty = OTHER_WEIGHT * other_err + ENGLISH_WEIGHT * en_err
    elif other_n:
        penalty = other_err
    else:
        penalty = en_err
    return Score(
        pair=pair,
        reward=max(0.0, 1.0 - penalty),
        other_error=other_err,
        english_error=en_err,
        wer=min(wer, 1.0),
        other_tokens=other_n,
        english_tokens=en_n,
        hits=tuple(hits),
        other_hits=tuple(h for h, l in zip(hits, langs) if l == spec.other),
        reference_tokens=tuple(ref_tokens),
        reference_langs=tuple(langs),
    )
