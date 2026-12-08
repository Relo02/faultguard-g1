"""Configuration: YAML files validated by pydantic models (ConfigLoader)."""

from __future__ import annotations

import hashlib
import os
import json
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .platform import current_platform
from .topology import RobotTopology


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Cfg):
    data_dir: Path | None = None
    models_dir: Path | None = None
    episodes_dir: Path | None = None
    sessions_dir: Path | None = None
    campaigns_dir: Path | None = None
    records_db: Path | None = None

    def resolved(self) -> "PathsConfig":
        env = os.environ.get("FG_DATA_DIR")
        root = (self.data_dir or (Path(env) if env else current_platform().data_dir())).expanduser()
        return PathsConfig(
            data_dir=root,
            models_dir=(self.models_dir or root / "models").expanduser(),
            episodes_dir=(self.episodes_dir or root / "episodes").expanduser(),
            sessions_dir=(self.sessions_dir or root / "sessions").expanduser(),
            campaigns_dir=(self.campaigns_dir or root / "campaigns").expanduser(),
            records_db=(self.records_db or root / "records.sqlite").expanduser(),
        )


class SourceConfig(_Cfg):
    kind: str = "sim"
    params: dict[str, Any] = Field(default_factory=dict)


class RecorderConfig(_Cfg):
    retention_s: float = Field(600.0, gt=0)
    lateness_s: float = Field(0.2, ge=0)
    gap_s: float = Field(0.15, gt=0)
    frames: int = Field(8, ge=1)


class CheckConfig(_Cfg):
    name: str
    enabled: bool = True
    weight: float = Field(1.0, gt=0, le=1)
    params: dict[str, Any] = Field(default_factory=dict)


class StrategyConfig(_Cfg):
    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class StateMachineParams(_Cfg):
    theta_s: float = 0.50
    theta_c: float = 0.70
    theta_h: float = 0.30
    k_c: int = Field(4, ge=1)
    k_h: int = Field(4, ge=1)
    rho_min: float = Field(0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _ordered(self) -> "StateMachineParams":
        if not self.theta_h < self.theta_s <= self.theta_c:
            raise ValueError("thresholds must satisfy theta_h < theta_s <= theta_c")
        return self


class StateMachineConfig(_Cfg):
    default: StateMachineParams = StateMachineParams()
    classes: dict[str, dict[str, float]] = Field(default_factory=dict)

    def for_class(self, cls: str) -> StateMachineParams:
        override = self.classes.get(cls)
        if not override:
            return self.default
        return StateMachineParams(**{**self.default.model_dump(), **override})

    @model_validator(mode="after")
    def _classes_valid(self) -> "StateMachineConfig":
        for cls in self.classes:
            self.for_class(cls)
        return self


class StageConfig(_Cfg):
    window_s: float = Field(1.0, gt=0)
    hop_s: float = Field(0.5, gt=0)
    default_interval_s: float = Field(60.0, gt=0)
    max_interval_s: float = Field(300.0, gt=0)
    workers: int | None = Field(None, ge=1)
    time_limit_s: float | None = 1.5
    checks_mode: Literal["hybrid", "rule_only"] = "hybrid"
    tau_amb: float = Field(0.30, ge=0, le=1)
    checks: list[CheckConfig] = Field(default_factory=list)
    implicit_checks: list[str] = Field(default_factory=list)
    screening_checks: list[str] = Field(default_factory=list)
    fusion: StrategyConfig = StrategyConfig(name="noisy_or")
    classifier: StrategyConfig = StrategyConfig(name="signature")
    state_machine: StateMachineConfig = StateMachineConfig()

    def enabled_checks(self) -> list[CheckConfig]:
        return [c for c in self.checks if c.enabled]


class ToolsConfig(_Cfg):
    n_iter: int = Field(3, ge=1)
    allow_images: bool = False  # camera images leave the server only if enabled (NFR20)
    allow: dict[str, list[str]] = Field(default_factory=dict)


class LLMConfig(_Cfg):
    provider: str = "anthropic"
    model: str = "claude-opus-5-5"
    base_url: str | None = None
    api_key_env: str = "ANTHROPIC_API_KEY"
    timeout_s: float = Field(20.0, gt=0)
    max_tokens: int = Field(8000, gt=0)
    effort: str = "low"  # reasoning effort of providers that support it; latency is bounded by timeout_s


class OrchestratorConfig(_Cfg):
    planner: str = "llm"
    max_steps: int = Field(8, ge=1)
    llm: LLMConfig = LLMConfig()
    symptoms: dict[str, list[str]] = Field(default_factory=dict)


class ReportsConfig(_Cfg):
    revisions: int = Field(1, ge=0)
    foreign_terms: list[str] = Field(default_factory=list)


class RecordsConfig(_Cfg):
    t_clear_s: float = Field(30.0, ge=0)


class ServerConfig(_Cfg):
    host: str = "127.0.0.1"
    port: int = 8080
    conversation_timeout_s: float = Field(240.0, gt=0)  # longest wait for the Orchestrator's reply
    snapshots_kept: int = Field(200, ge=1)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class PluginsConfig(_Cfg):
    modules: list[str] = Field(default_factory=list)


class AppConfig(_Cfg):
    paths: PathsConfig = PathsConfig()
    topology: str = "g1"
    source: SourceConfig = SourceConfig()
    recorder: RecorderConfig = RecorderConfig()
    stage: StageConfig = StageConfig()
    tools: ToolsConfig = ToolsConfig()
    orchestrator: OrchestratorConfig = OrchestratorConfig()
    reports: ReportsConfig = ReportsConfig()
    records: RecordsConfig = RecordsConfig()
    server: ServerConfig = ServerConfig()
    plugins: PluginsConfig = PluginsConfig()
    lockstep: bool = False

    def with_overrides(self, overrides: dict) -> "AppConfig":
        return AppConfig.model_validate(deep_merge(self.model_dump(mode="json"), overrides))

    def stage_hash(self, extra: dict | None = None) -> str:
        """Hash of everything that can influence a finding (used in finding ids)."""
        payload = {
            "stage": self.stage.model_dump(mode="json", exclude={"workers", "time_limit_s"}),
            "recorder": self.recorder.model_dump(mode="json"),
            "topology": self.topology,
            "extra": extra or {},
        }
        return canonical_hash(payload)


def canonical_hash(obj: Any, length: int = 16) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _packaged(name: str) -> str:
    return resources.files("fg.config").joinpath(name).read_text(encoding="utf-8")


def load_yaml(path: Path | str) -> dict:
    with open(Path(path).expanduser(), "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: Path | str | None = None, overrides: dict | None = None) -> AppConfig:
    """Packaged defaults, then the user's file, then explicit overrides."""
    data = yaml.safe_load(_packaged("default.yaml")) or {}
    if path is not None:
        data = deep_merge(data, load_yaml(path))
    if overrides:
        data = deep_merge(data, overrides)
    return AppConfig.model_validate(data)


def load_topology(ref: str) -> RobotTopology:
    """A packaged topology by name (``g1``) or any YAML file by path."""
    candidate = Path(ref).expanduser()
    if candidate.suffix in (".yaml", ".yml") and candidate.exists():
        return RobotTopology.from_dict(load_yaml(candidate))
    return RobotTopology.from_dict(yaml.safe_load(_packaged(f"{ref}_topology.yaml")))


def file_digest(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
