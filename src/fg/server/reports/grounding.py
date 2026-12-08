"""Grounding Validator (FR37, FR38): every component, fault type, verdict and number of a
narrative must appear in the findings it is about. The rules are code, not prompts."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from fg.core.topology import RobotTopology
from fg.schemas import Finding, Verdict, Violation

from .vocabulary import Mention, Vocabulary, normalise

_SENTENCE = re.compile(r"(?<=[.!?;:])\s+|\n+")
_NUMBER = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)(\s?%)?")
_NEGATION = re.compile(r"\b(no|not|none|never|without|neither|nor|ruled out|rules out|negative|absent|check|checks|checked)\b")


def numbers_in(text: str) -> list[tuple[float, int, bool, str]]:
    """(value, decimals, is_percent, literal) of every number that is not part of an
    identifier such as ``F1``, ``fd-7c1e2a`` or ``thumb_0``."""
    out = []
    for m in _NUMBER.finditer(text):
        i = m.start()
        if i >= 2 and text[i - 1] == "-" and text[i - 2].isalpha():
            continue  # suffix of an identifier
        tail = text[m.end(1):m.end(1) + 8].lower()
        if re.match(r"[a-z_]", tail) and not re.match(r"(hz|rad|ms|min|s|x|m)(?![a-z0-9_])", tail):
            continue  # a digit glued to a word ("7c1e2a"): an identifier, not a quantity
        literal = m.group(1).replace(",", ".")
        decimals = len(literal.split(".")[1]) if "." in literal else 0
        out.append((float(literal), decimals, bool(m.group(2)), m.group(0).strip()))
    return out


@dataclass
class Grounds:
    """What a narrative may refer to: the findings shown in the report, and the operator's
    own words."""

    components: set[str] = field(default_factory=set)        # with a finding in the report
    related: set[str] = field(default_factory=set)           # their streams, and what the prompt named
    regions: set[str] = field(default_factory=set)
    hypotheses: set[str] = field(default_factory=set)        # fault types the findings propose
    examined: set[str] = field(default_factory=set)          # fault types whose check ran
    verdicts: dict[str, Verdict] = field(default_factory=dict)
    region_of: dict[str, str | None] = field(default_factory=dict)
    numbers: list[float] = field(default_factory=list)
    background: set[Verdict] = field(default_factory=set)   # verdicts of everything examined

    @classmethod
    def build(cls, findings: Iterable[Finding], topology: RobotTopology, fault_of_check: dict[str, str],
              vocabulary: Vocabulary, prompt: str = "", prompt_time: float | None = None,
              extra_numbers: Iterable[float] = (), examined: Iterable[Finding] = ()) -> "Grounds":
        g = cls()
        findings = list(findings)
        for f in findings:
            g.components.add(f.component)
            g.verdicts[f.component] = f.verdict
            g.region_of[f.component] = f.region
            if f.region:
                g.regions.add(f.region)
            comp = topology.components.get(f.component)
            if comp is not None:
                g.related.update(topology.stream_component(s) for s in comp.streams)
            if f.attributed_to:
                g.related.add(f.attributed_to)
            g.hypotheses.update(h.fault_type for h in f.hypotheses)
            g.examined.update(fault_of_check.get(name, name) for name in f.checks)
            g.numbers.extend(_finding_numbers(f, prompt_time))
        # statements about the whole examination ("the other 6 joints are healthy")
        for group in (findings, list(examined)):
            counts: dict[Verdict, int] = {}
            for f in group:
                counts[f.verdict] = counts.get(f.verdict, 0) + 1
                g.background.add(f.verdict)
            g.numbers.extend([float(len(group)), *map(float, counts.values())])
            g.numbers.extend(float(len(group) - n) for n in counts.values())
            if group:
                t0, t1 = min(f.t0 for f in group), max(f.t1 for f in group)
                g.numbers.extend([t0, t1, t1 - t0])
        g.numbers.extend(extra_numbers)
        # the operator's own words are not claims of the model
        g.numbers.extend(value for value, *_ in numbers_in(prompt))
        for m in vocabulary.mentions(prompt):
            if m.kind == "component":
                g.related.add(m.ref)
            elif m.kind == "region":
                g.regions.add(m.ref)
        return g


def _finding_numbers(f: Finding, prompt_time: float | None) -> list[float]:
    times = [t for t in (f.first_suspected_s, f.confirmed_s, f.t0, f.t1, f.requested_t0, f.requested_t1)
             if t is not None]
    out = [f.coverage, 100.0 * f.coverage, f.window_s, f.hop_s, float(f.windows),
           f.t1 - f.t0, f.requested_t1 - f.requested_t0, *times]
    if prompt_time is not None:
        out.extend(prompt_time - t for t in times)
    for t in (f.first_suspected_s, f.confirmed_s):
        if t is not None:
            out.extend([t - f.t0, f.t1 - t])
    for h in f.hypotheses:
        out.extend([h.confidence, 100.0 * h.confidence, float(h.rank)])
    for e in f.evidence:
        out.extend(map(float, (e.windows, e.windows_evaluable, e.windows_above_susp, e.windows_above_conf)))
        if e.max_likelihood is not None:
            out.extend([e.max_likelihood, 100.0 * e.max_likelihood])
        out.extend(value for value, *_ in numbers_in(e.explanation))
        for _, first, last in e.sample_ranges:
            out.extend([float(first), float(last), float(last - first + 1)])
    for item in f.not_evaluable:
        out.append(float(item.windows))
        out.extend(map(float, item.reasons.values()))
    return out


class GroundingValidator:
    def __init__(self, vocabulary: Vocabulary) -> None:
        self.vocabulary = vocabulary

    def check(self, texts: Iterable[str], grounds: Grounds) -> list[Violation]:
        violations: list[Violation] = []
        seen: set[tuple[str, str]] = set()

        def report(kind: str, text: str, message: str) -> None:
            if (kind, text) not in seen:
                seen.add((kind, text))
                violations.append(Violation(kind=kind, text=text, message=message))

        for text in texts:
            for sentence in filter(None, (s.strip() for s in _SENTENCE.split(text or ""))):
                self._sentence(sentence, grounds, report)
        return violations

    def _sentence(self, sentence: str, g: Grounds, report) -> None:
        mentions = self.vocabulary.mentions(sentence)
        negated = bool(_NEGATION.search(normalise(sentence)))
        about: set[str] = set()  # components with a finding that this sentence talks about
        for m in mentions:
            if m.kind == "component":
                if m.ref in g.components:
                    about.add(m.ref)
                elif m.ref not in g.related:
                    report("component", m.text, f"'{m.text}' is not a component of the findings of this report")
            elif m.kind == "region":
                members = {c for c, region in g.region_of.items() if region == m.ref}
                if members:
                    about.update(members)
                elif m.ref not in g.regions:
                    report("component", m.text, f"'{m.text}' is not a body region of the findings of this report")
            elif m.kind == "foreign":
                report("fault_type", m.text, f"'{m.text}' is not a fault type of the catalogue")
            elif m.kind == "fault_type":
                if m.ref in g.hypotheses or (m.ref in g.examined and negated):
                    continue
                report("fault_type", m.text, f"'{m.text}' is not a hypothesis of the findings of this report")
        for m in mentions:
            if m.kind != "verdict":
                continue
            _verdict(m, about, g, report)
        for value, decimals, percent, literal in numbers_in(sentence):
            if not _number_grounded(value, decimals, percent, g.numbers):
                report("number", literal, f"the value {literal} does not appear in the findings of this report")


def _verdict(m: Mention, about: set[str], g: Grounds, report) -> None:
    stated = Verdict(m.ref)
    scope = about or set(g.verdicts)
    if not about and stated in g.background:
        return
    if not any(g.verdicts[c] is stated for c in scope):
        actual = sorted({g.verdicts[c].value for c in scope}) or ["no finding"]
        report("verdict", m.text, f"'{m.text}' does not match the verdict of the findings it refers to "
                                  f"({', '.join(actual)})")


def _number_grounded(value: float, decimals: int, percent: bool, allowed: list[float]) -> bool:
    """A number is grounded if it equals a value of the findings at the precision at which
    it is written (0.87 matches 0.8731; 87% matches 0.8731)."""
    tol = 0.5 * 10.0 ** (-decimals) + 1e-9
    for v in allowed:
        if abs(abs(v) - value) <= tol:
            return True
        if percent and abs(100.0 * abs(v) - value) <= tol:
            return True
    return False
