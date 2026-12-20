"""Language pairs. A pair is data: a name, the non-English language it scores,
and a tagger that marks each reference token. The incentive never branches on
the pair, so adding Hindi-English means adding an entry here and a clip set."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Callable

ENGLISH = "en"

# Letters that only occur in Yoruba orthography among the two languages.
_YORUBA_LETTERS = set("ẹọṣ")
# Tone marks (acute, grave, macron) on vowels or syllabic n/m.
_TONE_MARKS = {"\u0301", "\u0300", "\u0304"}
# Common Yoruba words that are often written without diacritics.
YORUBA_BARE_WORDS = frozenset(
    """
    ni mo o a won wa ti si fun ko ki se ri lo bi je pe nko abi sha sa
    oga ejo jowo ese owo ile oja omo iya baba egbon aburo alhaji mama
    """.split()
)


def _tag_yoruba(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token)
    if any(ch in _YORUBA_LETTERS for ch in token) or any(m in decomposed for m in _TONE_MARKS):
        return "yo"
    if token in YORUBA_BARE_WORDS:
        return "yo"
    return ENGLISH


@dataclass(frozen=True)
class Pair:
    name: str  # e.g. "en-yo"
    other: str  # language code of the non-English side
    other_name: str
    tag: Callable[[str], str]  # normalised token -> language code


PAIRS: dict[str, Pair] = {
    "en-yo": Pair("en-yo", "yo", "Yoruba", _tag_yoruba),
}


def get_pair(name: str) -> Pair:
    try:
        return PAIRS[name]
    except KeyError:
        raise ValueError(f"unknown language pair {name!r}") from None
