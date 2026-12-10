"""Repair times: fixed, or sampled from a seeded distribution. ``None`` means until cleared by hand."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from isaac_cells.registry import Registry

RepairTime = float | Mapping[str, Any] | None
DISTRIBUTIONS: Registry[Callable[[np.random.Generator, Mapping[str, Any]], float]] = Registry(
    "repair distribution"
)


@DISTRIBUTIONS.register("fixed")
def _fixed(rng: np.random.Generator, p: Mapping[str, Any]) -> float:
    return float(p["value"])


@DISTRIBUTIONS.register("exponential")
def _exponential(rng: np.random.Generator, p: Mapping[str, Any]) -> float:
    return float(rng.exponential(float(p["mean"])))


@DISTRIBUTIONS.register("lognormal")
def _lognormal(rng: np.random.Generator, p: Mapping[str, Any]) -> float:
    """``mean`` (s) and ``sigma`` (of the log); the log's mean is set so the samples' mean is ``mean``."""
    sigma = float(p.get("sigma", 0.5))
    mu = math.log(float(p["mean"])) - sigma**2 / 2
    return float(rng.lognormal(mu, sigma))


@DISTRIBUTIONS.register("uniform")
def _uniform(rng: np.random.Generator, p: Mapping[str, Any]) -> float:
    return float(rng.uniform(float(p["low"]), float(p["high"])))


def sample_repair(spec: RepairTime, rng: np.random.Generator) -> float | None:
    """Seconds until repair: a number as is, ``{"dist": name, ...}`` sampled, ``None`` for never."""
    if spec is None:
        return None
    if isinstance(spec, Mapping):
        return DISTRIBUTIONS[str(spec.get("dist", "fixed"))](rng, spec)
    return float(spec)
