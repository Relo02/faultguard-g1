"""Assembles a Diagnostic Stage from configuration. Used by the server's composition
root and by the offline tools of the harness (episode screening, training)."""

from __future__ import annotations

from concurrent.futures import Executor
from pathlib import Path

import fg
from fg.core.calibration import Calibration
from fg.core.checks import CheckContext
from fg.core.config import AppConfig, file_digest
from fg.core.plugins import PluginRegistry, load_package, registry as default_registry
from fg.core.topology import RobotTopology

from ..recorder import ISnapshotProvider
from .assessment import Assessment, FaultLocalizer, FindingBuilder
from .catalogue import CheckCatalogue
from .classify import FaultClassifier
from .fsm import WindowStateMachine
from .fusion import EvidenceFusion
from .runner import CheckRunner
from .stage import DiagnosticStage
from .validator import IPromptBudget, RequestValidator

CHECKS_PACKAGE = "fg.server.stage.checks"


def model_digests(models_dir: Path | None) -> dict[str, str]:
    """Digest of every model and calibration file: part of the configuration hash, so a
    retrained model changes the finding identifiers (NFR7)."""
    if models_dir is None or not models_dir.is_dir():
        return {}
    return {p.name: file_digest(p) or "" for p in sorted(models_dir.iterdir()) if p.is_file()}


def build_catalogue(cfg: AppConfig, topology: RobotTopology, models_dir: Path | None,
                    registry: PluginRegistry | None = None) -> CheckCatalogue:
    load_package(CHECKS_PACKAGE)
    calibration = Calibration.load(models_dir / "calibration.json") if models_dir else Calibration()
    ctx = CheckContext(topology, calibration, models_dir, cfg.stage.checks_mode)
    return CheckCatalogue.build(cfg.stage, registry or default_registry, ctx)


def build_stage(cfg: AppConfig, topology: RobotTopology, snapshots: ISnapshotProvider, *,
                models_dir: Path | None = None, budget: IPromptBudget | None = None,
                pool: Executor | None = None, registry: PluginRegistry | None = None,
                catalogue: CheckCatalogue | None = None) -> DiagnosticStage:
    reg = registry or default_registry
    catalogue = catalogue or build_catalogue(cfg, topology, models_dir, reg)
    stage_cfg = cfg.stage
    fusion = EvidenceFusion(reg.create("fusion", stage_cfg.fusion.name, **stage_cfg.fusion.params), catalogue.weights)
    strategy = reg.create("classifier", stage_cfg.classifier.name, catalogue, models_dir=models_dir,
                          **stage_cfg.classifier.params)
    classifier = FaultClassifier(strategy, stage_cfg.tau_amb, list(catalogue.fault_types))
    builder = FindingBuilder(fg.__version__, cfg.stage_hash(model_digests(models_dir)), stage_cfg)
    assess = Assessment(fusion, classifier, FaultLocalizer(topology), WindowStateMachine(), builder,
                        catalogue, topology, stage_cfg)
    runner = CheckRunner(catalogue, topology, pool, None if cfg.lockstep else stage_cfg.time_limit_s)
    validator = RequestValidator(topology, catalogue, stage_cfg, budget)
    return DiagnosticStage(validator, snapshots, runner, assess, catalogue, topology, stage_cfg)
