"""From per-round transcript scores to on-chain weights.

Three rules, all preregistered:

1. Identical and near-identical answers share one reward. If k hotkeys return
   the same normalised transcript for a clip, or ones at least 95% alike
   character for character (a copy with a word or two changed), each gets its
   reward / k. Running ten hotkeys behind one
   model earns what one hotkey earns, so cloning buys nothing; with the
   subnet's registration collateral on, each clone also locks stake that only
   comes back through emission.
2. Late or missing answers score zero. There is no partial credit for timing out.
3. Weights follow an exponential moving average of round rewards, so one lucky
   clip does not move a miner far and one bad clip does not wipe it out.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from pathlib import Path

from .scoring import normalise

EMA_ALPHA = 0.1
NEAR_COPY = 0.95  # answers this alike count as one answer
TIMEOUT_SECONDS = 60.0  # PRD v1.1: measured CPU fine-tunes need ~25-30 s per clip


@dataclass(frozen=True)
class Answer:
    uid: int
    transcript: str | None  # None: no answer, error, or bad signature
    seconds: float


def round_rewards(answers: list[Answer], reward_of: dict[int, float]) -> dict[int, float]:
    """Apply rules 1 and 2 to one clip's raw rewards (uid -> reward in [0,1])."""
    out: dict[int, float] = {}
    keys: dict[int, str] = {}
    for a in answers:
        key = normalise(a.transcript) if a.transcript is not None else ""
        if a.transcript is None or a.seconds > TIMEOUT_SECONDS or not key:
            out[a.uid] = 0.0
            continue
        keys[a.uid] = key
    for uids in copy_groups(keys):
        for uid in uids:
            out[uid] = reward_of.get(uid, 0.0) / len(uids)
    return out


def copy_groups(keys: dict[int, str], threshold: float = NEAR_COPY) -> list[list[int]]:
    """Group uids whose normalised answers are identical or near-identical."""
    parent = {u: u for u in keys}

    def root(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    uids = sorted(keys)
    for i, a in enumerate(uids):
        for b in uids[i + 1:]:
            ka, kb = keys[a], keys[b]
            if ka == kb or SequenceMatcher(None, ka, kb, autojunk=False).ratio() >= threshold:
                parent[root(b)] = root(a)
    groups: dict[int, list[int]] = defaultdict(list)
    for u in uids:
        groups[root(u)].append(u)
    return list(groups.values())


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

    def save(self, path: str | Path, hotkeys: dict[int, str]) -> None:
        """Write scores with the hotkey each uid had, atomically, so a
        restarted validator resumes instead of starting every miner at zero."""
        data = {"alpha": self.alpha, "scores": {str(u): v for u, v in self.values.items()},
                "hotkeys": {str(u): h for u, h in hotkeys.items()}}
        tmp = Path(f"{path}.tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path, hotkeys: dict[int, str]) -> "MovingScores":
        """Read saved scores, dropping any uid whose hotkey has changed since."""
        p = Path(path)
        if not p.exists():
            return cls()
        data = json.loads(p.read_text())
        saved_keys = data.get("hotkeys", {})
        values = {int(u): float(v) for u, v in data["scores"].items()
                  if hotkeys.get(int(u)) is not None and saved_keys.get(u) == hotkeys.get(int(u))}
        return cls(alpha=float(data.get("alpha", EMA_ALPHA)), values=values)

    def weights(self) -> dict[int, float]:
        total = sum(v for v in self.values.values() if v > 0)
        if total <= 0:
            return {}
        return {uid: v / total for uid, v in self.values.items() if v > 0}
