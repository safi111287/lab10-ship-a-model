"""Validated settings shared by the training commands."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

PREFIX = "STATIONWATCH_"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    model_type: str = "logistic"
    logistic_c: float = 1.0
    forest_depth: int = 6
    threshold: float = 0.40
    runs_dir: str = "runs"
    registry_dir: str = "registry"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer from 0 to 4294967295")
        if self.model_type not in ("logistic", "forest"):
            raise ValueError("model_type must be logistic or forest")
        if not _number(self.logistic_c) or self.logistic_c <= 0:
            raise ValueError("logistic_c must be a finite positive number")
        if type(self.forest_depth) is not int or self.forest_depth < 1:
            raise ValueError("forest_depth must be a positive integer")
        if not _number(self.threshold) or not 0 < self.threshold < 1:
            raise ValueError("threshold must be strictly between 0 and 1")
        for name in ("runs_dir", "registry_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty path")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_config(path=None, environ=None, overrides=None):
    """Apply defaults, YAML, environment, and explicit overrides in order."""
    settings = {}
    converters = {
        "seed": int,
        "logistic_c": float,
        "forest_depth": int,
        "threshold": float,
    }
    names = {field.name for field in fields(Config)}

    def update(layer, source, parse=False):
        if not isinstance(layer, Mapping):
            raise ValueError(f"{source} must contain setting names and values")
        for key, value in layer.items():
            if key not in names:
                raise ValueError(f"Unknown setting {key!r} in {source}")
            try:
                settings[key] = (
                    converters[key](value) if parse and key in converters else value
                )
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    f"Invalid value for {key} in {source}: {value!r}"
                ) from exc
        # Reject invalid values in each source even if a later source would hide them.
        Config(**settings)

    if path is not None:
        try:
            contents = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as exc:
            raise ValueError(f"Cannot read configuration {path}: {exc}") from exc
        update({} if contents is None else contents, f"YAML file {path}")
    env = os.environ if environ is None else environ
    update(
        {
            key[len(PREFIX) :].lower(): value
            for key, value in env.items()
            if key.startswith(PREFIX)
        },
        "environment",
        parse=True,
    )
    update({} if overrides is None else overrides, "command line")
    return Config(**settings)
