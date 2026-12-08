"""The words the Grounding Validator recognises: components, regions, streams, fault
types and verdicts. It is built from the topology and the catalogue, so a new component
or check extends it without code changes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Protocol

from fg.core.topology import RobotTopology
from fg.schemas import Verdict


class FaultTypeLike(Protocol):
    id: str
    label: str
    synonyms: tuple[str, ...]


@dataclass(frozen=True)
class Mention:
    kind: str   # "component" | "region" | "fault_type" | "foreign" | "verdict"
    ref: str    # component id, region name, fault type id, the foreign term, or the verdict
    text: str
    start: int
    end: int


VERDICT_WORDS: dict[Verdict, tuple[str, ...]] = {
    Verdict.CONFIRMED: ("confirmed",),
    Verdict.SUSPECTED: ("suspected", "possible fault", "possibly faulty"),
    Verdict.INCONCLUSIVE: ("inconclusive", "insufficient data"),
    Verdict.HEALTHY: ("healthy", "no evidence of a fault", "no fault"),
}
# wording that contains a verdict word without stating that verdict
NOT_A_VERDICT = ("first suspected", "not confirmed", "not been confirmed", "unconfirmed")

_SPACE = re.compile(r"[\s_\-]+")


def normalise(text: str) -> str:
    """Lower case; underscores, hyphens and runs of white space become one space.
    The result has the same length as the input only by accident: use it for matching."""
    return _SPACE.sub(" ", text.lower()).strip()


class Vocabulary:
    def __init__(self, topology: RobotTopology, fault_types: Iterable[FaultTypeLike],
                 foreign_terms: Iterable[str] = ()) -> None:
        phrases: dict[str, tuple[str, str]] = {}

        def add(phrase: str, kind: str, ref: str) -> None:
            key = normalise(phrase)
            if len(key) >= 2:
                phrases.setdefault(key, (kind, ref))

        # most specific first: a phrase registered earlier wins a tie
        for c in topology.components.values():
            for phrase in (c.label, c.id, c.name, *c.aliases):
                add(phrase, "component", c.id)
        for stream in topology.streams:
            add(stream, "component", topology.stream_component(stream))
        for r in topology.regions.values():
            for phrase in (r.label, f"region:{r.name}", r.name, *r.aliases):
                add(phrase, "region", r.name)
        for ft in fault_types:
            add(ft.label, "fault_type", ft.id)
            add(ft.id, "fault_type", ft.id)
            for synonym in ft.synonyms:
                # one-word synonyms ("gap", "anomaly") are ordinary English: they guide the
                # rule-based planner but are too ambiguous to count as a claim in a narrative
                if " " in normalise(synonym):
                    add(synonym, "fault_type", ft.id)
        for term in foreign_terms:
            add(term, "foreign", normalise(term))
        for verdict, words in VERDICT_WORDS.items():
            for word in words:
                add(word, "verdict", verdict.value)
        self._phrases = phrases
        ordered = sorted(phrases, key=lambda p: (-len(p), p))
        self._pattern = re.compile(r"(?<![a-z0-9])(?:" + "|".join(re.escape(p) for p in ordered) + r")(?![a-z0-9])")
        self._not_verdict = re.compile("|".join(re.escape(p) for p in NOT_A_VERDICT))

    def mentions(self, text: str) -> list[Mention]:
        """Non-overlapping mentions in a text, longest phrase first at each position."""
        norm = normalise(text)
        norm = self._not_verdict.sub(lambda m: " " * len(m.group()), norm)
        out = []
        for m in self._pattern.finditer(norm):
            kind, ref = self._phrases[m.group()]
            out.append(Mention(kind, ref, m.group(), m.start(), m.end()))
        return out
