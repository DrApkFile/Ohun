"""From per-round transcript scores to on-chain weights.

Three rules, all preregistered:

1. Identical answers share one reward. If k hotkeys return the same normalised
   transcript for a clip, each gets reward / k. Running ten hotkeys behind one
   model earns what one hotkey earns, so cloning buys nothing; with the
   subnet's registration collateral on, each clone also locks stake that only
   comes back through emission.
2. Late or missing answers score zero. There is no partial credit for timing out.
3. Weights follow an exponential moving average of round rewards, so one lucky
   clip does not move a miner far and one bad clip does not wipe it out.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .scoring import normalise

EMA_ALPHA = 0.1
TIMEOUT_SECONDS = 60.0  # PRD v1.1: measured CPU fine-tunes need ~25-30 s per clip


@dataclass(frozen=True)
class Answer:
    uid: int
    transcript: str | None  # None: no answer, error, or bad signature
    seconds: float


def round_rewards(answers: list[Answer], reward_of: dict[int, float]) -> dict[int, float]:
    """Apply rules 1 and 2 to one clip's raw rewards (uid -> reward in [0,1])."""
    groups: dict[str, list[int]] = defaultdict(list)
    out: dict[int, float] = {}
    for a in answers:
        if a.transcript is None or a.seconds > TIMEOUT_SECONDS:
            out[a.uid] = 0.0
            continue
        key = normalise(a.transcript)
        if not key:
            out[a.uid] = 0.0
            continue
        groups[key].append(a.uid)
    for uids in groups.values():
        share = len(uids)
        for uid in uids:
            out[uid] = reward_of.get(uid, 0.0) / share
    return out


@dataclass
class MovingScores:
    alpha: float = EMA_ALPHA
    values: dict[int, float] = field(default_factory=dict)

    def update(self, rewards: dict[int, float]) -> None:
        for uid, r in rewards.items():
            prev = self.values.get(uid, 0.0)
            self.values[uid] = (1 - self.alpha) * prev + self.alpha * r

    def forget(self, uid: int) -> None:
        """Call when a uid changes hotkey, so a new miner starts from zero."""
        self.values.pop(uid, None)

    def weights(self) -> dict[int, float]:
        total = sum(v for v in self.values.values() if v > 0)
        if total <= 0:
            return {}
        return {uid: v / total for uid, v in self.values.items() if v > 0}
