"""Shared experimental-protocol definitions for saddle escape studies."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Iterable


class EventName(str, Enum):
    GEO = "geo"
    TAN = "tan"
    GOOD = "good"
    PRODUCTIVE = "productive_exit"


class CensorReason(str, Enum):
    STEP_LIMIT = "step_limit"
    COMPONENT_BUDGET = "component_budget"
    NONFINITE_STATE = "nonfinite_state"
    NONFINITE_OBJECTIVE = "nonfinite_objective"
    DIVERGED = "diverged"
    TECHNICAL_FAILURE = "technical_failure"


@dataclass(frozen=True)
class ProductiveExit:
    """A fixed-window definition of loss-qualified productive progress."""

    delta: float
    post_escape_windows: tuple[int, ...] = (25, 100)

    def __post_init__(self):
        if (not isinstance(self.delta, (int, float))
                or not math.isfinite(float(self.delta))
                or float(self.delta) < 0):
            raise ValueError("productive-exit delta must be finite and nonnegative")
        if (not isinstance(self.post_escape_windows, tuple)
                or not self.post_escape_windows
                or any(type(window) is not int or window < 1
                       for window in self.post_escape_windows)
                or tuple(sorted(set(self.post_escape_windows))) != self.post_escape_windows):
            raise ValueError(
                "post_escape_windows must be sorted unique positive integers"
            )

    def qualifies(self, initial_loss: float, current_loss: float) -> bool:
        return (
            initial_loss == initial_loss
            and current_loss == current_loss
            and current_loss <= initial_loss - self.delta
        )


@dataclass(frozen=True)
class SaddleRegion:
    """Rectangular diagnostic region in a declared coordinate system."""

    tangent_boundary: float
    transverse_boundary: float
    strict_saddle_proxy: bool = False

    def __post_init__(self) -> None:
        if (not isinstance(self.tangent_boundary, (int, float))
                or not isinstance(self.transverse_boundary, (int, float))
                or self.tangent_boundary <= 0
                or self.transverse_boundary <= 0):
            raise ValueError("Saddle-region boundaries must be positive finite numbers")

    def contains(self, tangent_abs: float, transverse_abs: float) -> bool:
        return (tangent_abs < self.tangent_boundary
                and transverse_abs < self.transverse_boundary)

    def boundary_reason(self, tangent_abs: float, transverse_abs: float):
        tangent = tangent_abs >= self.tangent_boundary
        transverse = transverse_abs >= self.transverse_boundary
        if tangent and transverse:
            return "both"
        if tangent:
            return "tangent"
        if transverse:
            return "transverse"
        return None


@dataclass(frozen=True)
class FormalEscapeRegion:
    """Formal axis-aligned escape region for smooth and nonsmooth 2-D profiles."""

    profile: str
    tangent_boundary: float
    transverse_boundary: float
    objective_delta: float
    strict_saddle_proxy: bool

    def __post_init__(self):
        if self.profile not in (
            "smooth_quartic_saddle",
            "nonsmooth_active_manifold",
        ):
            raise ValueError("Unsupported 2-D escape profile")
        if (not math.isfinite(self.tangent_boundary)
                or not math.isfinite(self.transverse_boundary)
                or not math.isfinite(self.objective_delta)
                or self.tangent_boundary <= 0
                or self.transverse_boundary <= 0
                or self.objective_delta < 0):
            raise ValueError("Escape-region boundaries must be finite and positive")

    def classify(self, u: float, v: float, c: float = 0.25):
        if not math.isfinite(u) or not math.isfinite(v):
            return "invalid_coordinates", None
        if self.profile == "nonsmooth_active_manifold":
            transverse = abs(v - c * u * u)
        else:
            transverse = abs(v)
        tangent = abs(u)
        tangent_exit = tangent >= self.tangent_boundary
        transverse_exit = transverse >= self.transverse_boundary
        if tangent_exit and transverse_exit:
            reason = "both"
            status = "outside"
        elif tangent_exit:
            reason = "tangent"
            status = "outside"
        elif transverse_exit:
            reason = "transverse"
            status = "outside"
        else:
            reason = None
            status = "inside"
        return status, reason


@dataclass(frozen=True)
class CostBudget:
    """Component-oracle limits by purpose."""

    train: int | None = None
    calibration: int | None = None
    diagnostics: int | None = None
    total: int | None = None

    def __post_init__(self):
        for value in (self.train, self.calibration, self.diagnostics, self.total):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Cost-budget limits must be nonnegative integers")

    def exceeded(self, *, train: int, calibration: int,
                 diagnostics: int, total: int) -> bool:
        return any((
            self.train is not None and train >= self.train,
            self.calibration is not None and calibration >= self.calibration,
            self.diagnostics is not None and diagnostics >= self.diagnostics,
            self.total is not None and total >= self.total,
        ))

    def at_or_above_limit(self, *, train: int, calibration: int,
                          diagnostics: int, total: int) -> bool:
        return self.exceeded(
            train=train,
            calibration=calibration,
            diagnostics=diagnostics,
            total=total,
        )


def validate_measurement_iterations(
    iterations: Iterable[int],
    *,
    step_limit: int,
) -> list[int]:
    """Validate sorted, unique, fixed measurement checkpoints."""
    if not isinstance(iterations, list) or not iterations:
        raise ValueError("measurement_iterations must be a nonempty list")
    if (iterations != sorted(set(iterations))
            or any(type(k) is not int or not 0 <= k <= step_limit
                   for k in iterations)):
        raise ValueError(
            "measurement_iterations must be sorted, unique and within step_limit"
        )
    return list(iterations)


def classify_censor(
    *,
    attempted_iteration: int,
    step_limit: int,
    budget_exceeded: bool,
    nonfinite_state: bool,
    nonfinite_objective: bool,
) -> CensorReason | None:
    if nonfinite_state:
        return CensorReason.NONFINITE_STATE
    if nonfinite_objective:
        return CensorReason.NONFINITE_OBJECTIVE
    if budget_exceeded:
        return CensorReason.COMPONENT_BUDGET
    if attempted_iteration >= step_limit:
        return CensorReason.STEP_LIMIT
    return None
