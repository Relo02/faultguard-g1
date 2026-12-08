"""Window-level diagnostic state machine (RASD 3.2.1, transitions W0-W5).

It has no identity and no persistence, so it is a pure function: the verdict depends
only on the sequence of fused scores and the parameters (FR30-FR34).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from fg.core.config import StateMachineParams
from fg.schemas import Verdict

HEALTHY, SUSPECTED, CONFIRMED = Verdict.HEALTHY, Verdict.SUSPECTED, Verdict.CONFIRMED


@dataclass(frozen=True)
class WindowOutcome:
    verdict: Verdict
    state: Verdict  # state after the last window, before the coverage rule
    coverage: float
    first_suspected: int | None  # window index of the suspicion that led to the final state
    confirmed: int | None
    states: tuple[Verdict, ...]


class WindowStateMachine:
    @staticmethod
    def evaluate(scores: Sequence[float | None], params: StateMachineParams) -> WindowOutcome:
        state = HEALTHY
        above = below = 0  # consecutive evaluable windows at/above theta_c, below theta_h
        first_suspected: int | None = None
        confirmed: int | None = None
        evaluable = 0
        states: list[Verdict] = []
        for k, e in enumerate(scores):
            if e is None:  # not evaluable: neither advances nor resets the counters
                states.append(state)
                continue
            evaluable += 1
            if state is HEALTHY:
                if e >= params.theta_s:  # W1
                    state, first_suspected, above, below = SUSPECTED, k, 0, 0
                # else W0
            if state is SUSPECTED:  # the window of W1 counts towards confirmation
                above = above + 1 if e >= params.theta_c else 0
                below = below + 1 if e < params.theta_h else 0
                if above >= params.k_c:  # W3
                    state, confirmed = CONFIRMED, k
                elif below >= params.k_h:  # W2
                    state, first_suspected, above, below = HEALTHY, None, 0, 0
                # else W4
            # CONFIRMED: W5, latched until the end of the interval
            states.append(state)
        coverage = evaluable / len(scores) if len(scores) else 0.0
        verdict = Verdict.INCONCLUSIVE if coverage < params.rho_min else state
        return WindowOutcome(verdict, state, coverage, first_suspected, confirmed, tuple(states))
