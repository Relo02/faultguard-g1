"""Evidence fusion: the likelihoods of a (target, window) become one fused score (FR24)."""

from __future__ import annotations

from typing import Protocol, Sequence

from fg.core.checks import CheckResult
from fg.core.plugins import plugin


class FusionPolicy(Protocol):
    def fuse(self, scores: Sequence[tuple[float, float]]) -> float:
        """Combine (likelihood, weight) pairs of the evaluable checks."""


@plugin("fusion", "noisy_or")
class NoisyOrFusion:
    """e = 1 - prod_i (1 - w_i f_i): any check can raise the score, none can lower it."""

    def fuse(self, scores: Sequence[tuple[float, float]]) -> float:
        rest = 1.0
        for likelihood, weight in scores:
            rest *= 1.0 - weight * likelihood
        return 1.0 - rest


@plugin("fusion", "max")
class MaxFusion:
    def fuse(self, scores: Sequence[tuple[float, float]]) -> float:
        return max((w * f for f, w in scores), default=0.0)


class EvidenceFusion:
    def __init__(self, policy: FusionPolicy, weights: dict[str, float]) -> None:
        self.policy = policy
        self.weights = weights

    def fuse(self, cells: Sequence[CheckResult]) -> float | None:
        """Fused score of the evaluable cells; None if none is evaluable."""
        scores = [(c.likelihood, self.weights.get(c.check, 1.0)) for c in cells if c.likelihood is not None]
        if not scores:
            return None
        return min(1.0, max(0.0, float(self.policy.fuse(scores))))
