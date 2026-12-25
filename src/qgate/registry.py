"""Load the YAML configs into typed objects.

`load_registry` reads `configs/models.yaml`, `configs/eval_suite.yaml`,
`configs/gate.yaml`, `configs/hosts.yaml`, and every file under `configs/recipes/` into
frozen dataclasses. Lookups raise a clear error when a model, recipe, or host id is
unknown, so a typo fails at load time rather than deep inside a GPU run.

This module has no heavy dependencies. It imports only PyYAML and the standard library,
so config loading and the tests around it run without CUDA, vLLM, or a model download.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a config file is missing, malformed, or references an unknown id."""


# --------------------------------------------------------------------------------------
# Typed specs
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """One model in the registry."""

    key: str
    hf_id: str
    kind: str  # "dense" or "moe"
    default: bool
    host_class: str
    params: dict[str, Any] = field(default_factory=dict)
    notes: str = ""


@dataclass(frozen=True)
class Calibration:
    """Calibration data settings for a recipe."""

    dataset: str = "ultrachat_200k"
    num_samples: int = 512
    max_seq_length: int = 2048


@dataclass(frozen=True)
class RecipeSpec:
    """One quantization recipe."""

    name: str
    label: str
    method: str  # "quantization" | "gptq" | "awq"
    scheme: str  # "FP8" | "W4A16" | "NVFP4" | ...
    targets: tuple[str, ...]
    ignore: tuple[str, ...]
    group_size: int | None
    requires_blackwell: bool
    calibration: Calibration
    dampening_frac: float | None = None
    expected: str = ""

    @property
    def needs_calibration(self) -> bool:
        """Static schemes need calibration; a purely dynamic scheme does not."""
        return not self.scheme.endswith("_DYNAMIC")


@dataclass(frozen=True)
class HostSpec:
    """One hardware host."""

    key: str
    label: str
    compute_capability: str
    fp8: bool
    fp4: bool
    hbm_gb: float
    bandwidth_tb_s: float
    dollars_per_hour: float | None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def cc_tuple(self) -> tuple[int, int]:
        major, _, minor = self.compute_capability.partition(".")
        return int(major), int(minor or 0)


@dataclass(frozen=True)
class EvalTask:
    """One lm-evaluation-harness task in the suite."""

    id: str
    metric: str
    num_fewshot: int
    task_class: str  # "reasoning" | "general"
    limit: int | None
    note: str = ""
    # Number of subtasks when the lm-eval task is a group; the limit is split across them.
    subtasks: int = 1

    @property
    def is_reasoning(self) -> bool:
        return self.task_class == "reasoning"


@dataclass(frozen=True)
class EvalSuite:
    """The full task list plus suite-level defaults."""

    name: str
    default_limit: int | None
    tasks: tuple[EvalTask, ...]
    # Seed for choosing which documents a limited task scores.
    sample_seed: int = 0

    def task(self, task_id: str) -> EvalTask:
        for t in self.tasks:
            if t.id == task_id:
                return t
        raise ConfigError(f"unknown eval task {task_id!r}")


@dataclass(frozen=True)
class GatePolicy:
    """The gate thresholds. Policy defaults, not measurements."""

    overall_average_drop_max: float
    reasoning_task_drop_max: float
    general_task_drop_max: float
    min_throughput_ratio: float
    min_vram_ratio: float
    require_all: bool


# --------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Registry:
    """Everything the pipeline needs, loaded and validated."""

    models: dict[str, ModelSpec]
    recipes: dict[str, RecipeSpec]
    hosts: dict[str, HostSpec]
    suite: EvalSuite
    gate: GatePolicy
    config_dir: Path

    def model(self, key: str) -> ModelSpec:
        try:
            return self.models[key]
        except KeyError:
            known = ", ".join(sorted(self.models)) or "(none)"
            raise ConfigError(f"unknown model {key!r}; known models: {known}") from None

    def recipe(self, name: str) -> RecipeSpec:
        try:
            return self.recipes[name]
        except KeyError:
            known = ", ".join(sorted(self.recipes)) or "(none)"
            raise ConfigError(f"unknown recipe {name!r}; known recipes: {known}") from None

    def host(self, key: str) -> HostSpec:
        try:
            return self.hosts[key]
        except KeyError:
            known = ", ".join(sorted(self.hosts)) or "(none)"
            raise ConfigError(f"unknown host {key!r}; known hosts: {known}") from None


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigError(f"config file is not a mapping: {path}")
    return data


def _load_models(path: Path) -> dict[str, ModelSpec]:
    data = _read_yaml(path).get("models", {})
    out: dict[str, ModelSpec] = {}
    for key, spec in data.items():
        if "hf_id" not in spec:
            raise ConfigError(f"model {key!r} is missing hf_id")
        out[key] = ModelSpec(
            key=key,
            hf_id=spec["hf_id"],
            kind=spec.get("kind", "dense"),
            default=bool(spec.get("default", False)),
            host_class=spec.get("host_class", "single-gpu"),
            params=dict(spec.get("params", {})),
            notes=str(spec.get("notes", "")).strip(),
        )
    if not out:
        raise ConfigError(f"no models defined in {path}")
    return out


def _load_recipe_file(path: Path) -> RecipeSpec:
    spec = _read_yaml(path)
    required = ("name", "method", "scheme")
    for key in required:
        if key not in spec:
            raise ConfigError(f"recipe {path.name} is missing required field {key!r}")
    cal = spec.get("calibration", {}) or {}
    return RecipeSpec(
        name=spec["name"],
        label=spec.get("label", spec["name"]),
        method=spec["method"],
        scheme=spec["scheme"],
        targets=tuple(spec.get("targets", ["Linear"])),
        ignore=tuple(spec.get("ignore", ["lm_head"])),
        group_size=spec.get("group_size"),
        requires_blackwell=bool(spec.get("requires_blackwell", False)),
        calibration=Calibration(
            dataset=cal.get("dataset", "ultrachat_200k"),
            num_samples=int(cal.get("num_samples", 512)),
            max_seq_length=int(cal.get("max_seq_length", 2048)),
        ),
        dampening_frac=spec.get("dampening_frac"),
        expected=str(spec.get("expected", "")).strip(),
    )


def _load_recipes(recipe_dir: Path) -> dict[str, RecipeSpec]:
    if not recipe_dir.is_dir():
        raise ConfigError(f"recipe directory not found: {recipe_dir}")
    out: dict[str, RecipeSpec] = {}
    for path in sorted(recipe_dir.glob("*.yaml")):
        recipe = _load_recipe_file(path)
        out[recipe.name] = recipe
    if not out:
        raise ConfigError(f"no recipes found in {recipe_dir}")
    return out


def _load_hosts(path: Path) -> dict[str, HostSpec]:
    data = _read_yaml(path).get("hosts", {})
    out: dict[str, HostSpec] = {}
    for key, spec in data.items():
        out[key] = HostSpec(
            key=key,
            label=spec.get("label", key),
            compute_capability=str(spec.get("compute_capability", "0.0")),
            fp8=bool(spec.get("fp8", False)),
            fp4=bool(spec.get("fp4", False)),
            hbm_gb=float(spec.get("hbm_gb", 0)),
            bandwidth_tb_s=float(spec.get("bandwidth_tb_s", 0)),
            dollars_per_hour=spec.get("dollars_per_hour"),
            raw=dict(spec),
        )
    if not out:
        raise ConfigError(f"no hosts defined in {path}")
    return out


def _load_suite(path: Path) -> EvalSuite:
    data = _read_yaml(path)
    suite = data.get("suite", {})
    tasks_raw = data.get("tasks", [])
    if not tasks_raw:
        raise ConfigError(f"no tasks defined in {path}")
    tasks = tuple(
        EvalTask(
            id=t["id"],
            metric=t["metric"],
            num_fewshot=int(t.get("num_fewshot", 0)),
            task_class=t.get("class", "general"),
            limit=t.get("limit"),
            note=str(t.get("note", "")).strip(),
            subtasks=int(t.get("subtasks", 1)),
        )
        for t in tasks_raw
    )
    for t in tasks:
        if t.task_class not in ("reasoning", "general"):
            raise ConfigError(
                f"task {t.id!r} has class {t.task_class!r}; expected reasoning or general"
            )
    return EvalSuite(
        name=suite.get("name", "unnamed"),
        default_limit=suite.get("default_limit"),
        tasks=tasks,
        sample_seed=int(suite.get("sample_seed", 0)),
    )


def _load_gate(path: Path) -> GatePolicy:
    data = _read_yaml(path)
    acc = data.get("accuracy", {})
    eff = data.get("efficiency", {})
    dec = data.get("decision", {})
    policy = GatePolicy(
        overall_average_drop_max=float(acc.get("overall_average_drop_max", 1.0)),
        reasoning_task_drop_max=float(acc.get("reasoning_task_drop_max", 1.0)),
        general_task_drop_max=float(acc.get("general_task_drop_max", 2.0)),
        min_throughput_ratio=float(eff.get("min_throughput_ratio", 1.3)),
        min_vram_ratio=float(eff.get("min_vram_ratio", 1.3)),
        require_all=bool(dec.get("require_all", True)),
    )
    # A NaN threshold compares False against everything, which would switch its gate off.
    for name, value in dataclasses.asdict(policy).items():
        if name != "require_all" and not (math.isfinite(value) and value >= 0):
            raise ConfigError(f"{name} must be a finite, non-negative number, got {value}")
    return policy


# --------------------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------------------


def load_registry(
    config_dir: str | Path = "configs", suite_file: str = "eval_suite.yaml"
) -> Registry:
    """Load every config file under ``config_dir`` into a :class:`Registry`.

    Parameters
    ----------
    config_dir:
        Path to the ``configs/`` directory. Relative paths resolve against the current
        working directory.

    Raises
    ------
    ConfigError
        If any file is missing, malformed, or internally inconsistent.
    """

    root = Path(config_dir)
    return Registry(
        models=_load_models(root / "models.yaml"),
        recipes=_load_recipes(root / "recipes"),
        hosts=_load_hosts(root / "hosts.yaml"),
        suite=_load_suite(root / suite_file),
        gate=_load_gate(root / "gate.yaml"),
        config_dir=root,
    )


def as_dict(spec: Any) -> dict[str, Any]:
    """Convert a frozen dataclass spec to a plain dict, for the scorecard header."""
    if dataclasses.is_dataclass(spec):
        return dataclasses.asdict(spec)
    raise TypeError(f"not a dataclass: {type(spec)!r}")
