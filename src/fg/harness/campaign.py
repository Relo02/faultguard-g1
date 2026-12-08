"""Campaigns: many recordings, each with known injected faults (or none), run through the
pipeline and scored (RASD 2.4.10).

A campaign file lists its cases, or asks for them to be generated on the *held-out*
recordings of the last ``fg train`` run::

    name: demo
    planner: rule_based            # or llm
    diagnose: flagged              # flagged: only what the discriminator flags | all
    generate: {cases: 30, healthy_share: 0.3, seed: 0}
    cases:
      - case: noisy-elbow
        episode: humanoid_everyday/ep-007080
        seed: 1
        faults: [{type: encoder_noise, target: "joint:left_elbow", onset: 4.0}]
        prompts: [{text: "the left arm is shaking, what is wrong?"}]
        decisions: accept_all
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field

from fg.core.config import AppConfig
from fg.schemas import Decision

from .episodes import list_episodes, open_named
from .evaluation import case_result, summarise
from .faults import FaultSpec, random_fault
from .pipeline import Pipeline
from .training import held_out_episodes


class _Spec(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PromptSpec(_Spec):
    text: str
    ask_at: float | None = None      # seconds from the start of the episode; None: at its end
    follow_up: bool = False


class CaseSpec(_Spec):
    case: str
    episode: str
    seed: int = 0
    faults: list[FaultSpec] = Field(default_factory=list)
    prompts: list[PromptSpec] = Field(default_factory=list)
    decisions: Literal["accept_all", "dismiss_all"] | None = None


class GenerateSpec(_Spec):
    cases: int = Field(20, ge=1)
    healthy_share: float = Field(0.3, ge=0, le=1)
    seed: int = 0
    kinds: list[str] | None = None          # injector names; None: all registered
    episodes: str = "held_out"              # held_out, or a pattern such as "humanoid_everyday/*"


class CampaignSpec(_Spec):
    name: str = "campaign"
    planner: str = "rule_based"
    checks_mode: Literal["hybrid", "rule_only"] | None = None
    diagnose: Literal["flagged", "all"] = "flagged"
    generate: GenerateSpec | None = None
    cases: list[CaseSpec] = Field(default_factory=list)


def load_campaign(path: Path | str) -> CampaignSpec:
    return CampaignSpec.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def generate_cases(cfg: AppConfig, topology, spec: GenerateSpec) -> list[CaseSpec]:
    """Random cases, deterministic in the seed: exactly the given share without any fault, the rest with one
    random fault of a random kind, onset and magnitude on a random component."""
    paths = cfg.paths.resolved()
    if spec.episodes == "held_out":
        episodes = held_out_episodes(cfg)
        if episodes is None:
            raise RuntimeError("no train/evaluation split found: run 'fg train' first, or name the episodes")
    else:
        episodes = list_episodes(paths.episodes_dir, spec.episodes)
    if not episodes:
        raise RuntimeError("no episodes to generate cases on")
    rng = np.random.default_rng(spec.seed)
    healthy = set(rng.permutation(spec.cases)[: int(round(spec.healthy_share * spec.cases))].tolist())
    cases = []
    for k in range(spec.cases):
        episode = episodes[k % len(episodes)]
        faults = []
        if k not in healthy:
            duration = float(open_named(paths.episodes_dir, episode).meta.get("duration", 20.0))
            faults = [random_fault(topology, rng, duration, kinds=spec.kinds)]
        label = faults[0].type if faults else "healthy"
        cases.append(CaseSpec(case=f"g{k:03d}-{label}", episode=episode, seed=spec.seed * 1000 + k, faults=faults))
    return cases


async def run_campaign(cfg: AppConfig, spec: CampaignSpec, out_dir: Path, *, llm=None,
                       progress: Callable[[dict], None] | None = None) -> dict:
    """Run every case, write ``report.json``, ``metrics.csv`` and ``summary.html`` to ``out_dir``."""
    from .export import export

    if spec.checks_mode:
        cfg = cfg.model_copy(update={"stage": cfg.stage.model_copy(update={"checks_mode": spec.checks_mode})})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Pipeline(cfg, planner=spec.planner, llm=llm)
    cases = list(spec.cases) + (generate_cases(cfg, pipeline.topology, spec.generate) if spec.generate else [])
    (out_dir / "campaign.yaml").write_text(
        yaml.safe_dump({**spec.model_dump(mode="json", exclude={"cases", "generate"}),
                        "cases": [c.model_dump(mode="json") for c in cases]}, sort_keys=False), encoding="utf-8")
    results = []
    for case in cases:
        started = time.perf_counter()
        first_ask = min((p.ask_at for p in case.prompts if p.ask_at is not None), default=None)
        analysis = await pipeline.open(case.episode, case.faults, case.seed,
                                       session_dir=out_dir / "cases" / case.case, until=first_ask)
        try:
            flagged = analysis.screening.faulty if analysis.screening else True
            if spec.diagnose == "all" or flagged:
                for prompt in case.prompts or [None]:
                    if prompt is not None and prompt.ask_at is not None:
                        await analysis.app.advance(analysis.t_start + prompt.ask_at)
                    await pipeline.diagnose(analysis, prompt.text if prompt else None)
                    if case.decisions:
                        decision = Decision.ACCEPT if case.decisions == "accept_all" else Decision.DISMISS
                        for record in analysis.app.gateway.list_records():
                            if record["state"] == "CONFIRMED":
                                analysis.app.gateway.decide(record["record_id"], decision, by="harness", automatic=True)
            await analysis.app.advance(analysis.t_end + 0.5)
            await pipeline.oracle(analysis)
            result = case_result(case.case, analysis, cfg)
            result["wall_s"] = round(time.perf_counter() - started, 3)
        finally:
            await pipeline.close(analysis)
        results.append(result)
        if progress:
            progress(result)
    report = {"campaign": spec.name, "planner": spec.planner, "diagnose": spec.diagnose,
              "checks_mode": cfg.stage.checks_mode, "discriminator": pipeline.discriminator is not None,
              "metrics": summarise(results), "cases": results}
    export(report, out_dir)
    return report


def read_report(directory: Path | str) -> dict:
    return json.loads((Path(directory) / "report.json").read_text(encoding="utf-8"))
