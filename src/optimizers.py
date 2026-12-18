"""Basic optimizer updates; noise-matching and schedules are not fixed here."""

import math
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np


@dataclass(frozen=True)
class GradientEvaluation:
    gradient: np.ndarray
    component_evals: int


class GradientOracle(Protocol):
    def evaluate(
        self, x: np.ndarray, batch_size: int, rng: np.random.Generator
    ) -> GradientEvaluation: ...


@dataclass(frozen=True)
class FiniteSumOracle:
    """Mean of a uniform sample of components, without replacement per step."""

    population_size: int
    component_gradient: Callable[[np.ndarray, int], np.ndarray]

    def evaluate(self, x, batch_size, rng) -> GradientEvaluation:
        if (type(self.population_size) is not int or type(batch_size) is not int
                or not 1 <= batch_size <= self.population_size):
            raise ValueError("batch_size must be within the finite population")
        ids = (range(self.population_size) if batch_size == self.population_size else
               rng.choice(self.population_size, size=batch_size, replace=False))
        gradients = [np.asarray(self.component_gradient(x, int(i)), dtype=float) for i in ids]
        if any(g.shape != x.shape for g in gradients):
            raise ValueError("Each component gradient must match the state shape")
        return GradientEvaluation(np.mean(gradients, axis=0), batch_size)


@dataclass(frozen=True)
class StepResult:
    x: np.ndarray
    gradient: np.ndarray  # evaluated at the input state, not at x
    added_noise: np.ndarray
    expected_added_energy: float
    component_evals: int


class Optimizer(Protocol):
    @property
    def hyperparameters(self) -> dict: ...

    def step(self, x: np.ndarray, oracle: GradientOracle) -> StepResult: ...


class SGD:
    """Fixed-step SGD; the oracle owns sampling semantics and cost reporting."""

    def __init__(self, *, learning_rate: float, batch_size: int, seed: int):
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        if type(batch_size) is not int or batch_size < 1 or type(seed) is not int or seed < 0:
            raise ValueError("Expected positive integer batch_size and nonnegative integer seed")
        self.learning_rate, self.batch_size, self.seed = learning_rate, batch_size, seed
        batch_seed, noise_seed = np.random.SeedSequence(seed).spawn(2)
        self._batch_rng = np.random.default_rng(batch_seed)
        self._noise_rng = np.random.default_rng(noise_seed)

    @property
    def hyperparameters(self) -> dict:
        return {"learning_rate": self.learning_rate, "batch_size": self.batch_size,
                "seed": self.seed}

    def _noise(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        return np.zeros_like(x), 0.0

    def step(self, x: np.ndarray, oracle: GradientOracle) -> StepResult:
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
            raise ValueError("Expected a finite, nonempty vector")
        result = oracle.evaluate(x, self.batch_size, self._batch_rng)
        g = np.asarray(result.gradient, dtype=float)
        if g.shape != x.shape:
            raise ValueError("Oracle gradient must match state shape")
        if type(result.component_evals) is not int or result.component_evals < 0:
            raise ValueError("Oracle must return a nonnegative integer cost")
        noise, energy = self._noise(x)
        # Report the attempted cost even when the arithmetic produces a
        # nonfinite state; the caller decides how to classify/stop that run.
        with np.errstate(over="ignore", invalid="ignore"):
            updated = x - self.learning_rate * g + noise
        return StepResult(updated, g, noise, energy, result.component_evals)


class SGLD(SGD):
    """Fixed-temperature SGLD from the implementation card."""

    def __init__(
        self,
        *,
        temperature: float,
        temperature_schedule=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if temperature_schedule is not None and not callable(temperature_schedule):
            raise ValueError("temperature_schedule must be callable")
        self.temperature = temperature
        self.temperature_schedule = temperature_schedule
        self._step_index = 0

    @property
    def hyperparameters(self) -> dict:
        return {**super().hyperparameters, "temperature": self.temperature}

    def _noise(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        temperature = self.temperature
        if self.temperature_schedule is not None:
            temperature = self.temperature * self.temperature_schedule(self._step_index)
        variance = 2 * (self.learning_rate * temperature)
        if variance == 0:
            return super()._noise(x)
        return self._noise_rng.normal(size=x.shape) * math.sqrt(variance), variance * x.size

    def step(self, x: np.ndarray, oracle: GradientOracle) -> StepResult:
        result = super().step(x, oracle)
        self._step_index += 1
        return result


@dataclass(frozen=True)
class CovarianceMatch:
    """Matched isotropic SGLD setting for a batch-gradient covariance."""

    gradient_covariance_trace: float
    update_covariance_trace: float
    target_sgld_update_covariance_trace: float
    temperature: float
    dimension: int


def sgld_temperature_for_update_trace(
    *, learning_rate: float, dimension: int, target_update_trace: float
) -> float:
    """Return T for trace(2 * learning_rate * T * I) = target_update_trace."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if not math.isfinite(target_update_trace) or target_update_trace < 0:
        raise ValueError("target_update_trace must be finite and nonnegative")
    return target_update_trace / (2 * learning_rate * dimension)


@dataclass(frozen=True)
class PiecewiseTemperatureSchedule:
    """Preserve fixed total temperature-energy over a declared horizon."""

    horizon: int
    early_fraction: float
    early_multiplier: float
    late_multiplier: float

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if (not math.isfinite(self.early_fraction)
                or not 0 < self.early_fraction <= 1):
            raise ValueError("early_fraction must be in (0, 1]")
        if (not math.isfinite(self.early_multiplier)
                or not math.isfinite(self.late_multiplier)
                or self.early_multiplier < 0
                or self.late_multiplier < 0):
            raise ValueError("temperature multipliers must be finite and nonnegative")

    def multiplier(self, step_index: int) -> float:
        if not 0 <= step_index <= self.horizon:
            raise ValueError("step index must be within schedule horizon")
        early_steps = max(1, int(round(self.horizon * self.early_fraction)))
        return (
            self.early_multiplier
            if step_index < early_steps
            else self.late_multiplier
        )

    def __call__(self, step_index: int) -> float:
        return self.multiplier(step_index)

    @classmethod
    def for_equal_average_temperature(
        cls,
        *,
        horizon: int,
        early_fraction: float,
        early_multiplier: float,
    ) -> "PiecewiseTemperatureSchedule":
        if not math.isfinite(early_fraction) or not 0 < early_fraction <= 1:
            raise ValueError("early_fraction must be in (0, 1]")
        if not math.isfinite(early_multiplier) or early_multiplier < 0:
            raise ValueError("early_multiplier must be finite and nonnegative")
        early_steps = max(1, int(round(horizon * early_fraction)))
        late_steps = horizon - early_steps
        if early_steps >= horizon:
            late_multiplier = early_multiplier
        else:
            late_multiplier = (
                horizon - early_steps * early_multiplier
            ) / late_steps
            if late_multiplier < 0:
                raise ValueError("early_multiplier is too large for equal-energy schedule")
        return cls(
            horizon=horizon,
            early_fraction=early_fraction,
            early_multiplier=early_multiplier,
            late_multiplier=late_multiplier,
        )


def match_sgld_to_gradient_covariance(
    *, learning_rate: float, dimension: int, gradient_covariance: np.ndarray
) -> CovarianceMatch:
    """Match trace of SGD update covariance to isotropic SGLD update covariance.

    An SGD step using gradient covariance C has update covariance lr^2 C.
    The SGLD Gaussian update has covariance 2 lr T I. Matching traces yields
    T = lr * trace(C) / (2d).
    """
    if type(dimension) is not int or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    covariance = np.asarray(gradient_covariance, dtype=float)
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or covariance.shape != (dimension, dimension)
            or not np.isfinite(covariance).all()):
        raise ValueError("gradient_covariance must be a finite square covariance")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    symmetric = np.allclose(covariance, covariance.T, atol=1e-10, rtol=0)
    eigenvalues = np.linalg.eigvalsh(covariance)
    if not symmetric or eigenvalues.min(initial=0) < -1e-10:
        raise ValueError("gradient_covariance must be symmetric positive semidefinite")
    gradient_trace = float(np.trace(covariance))
    if gradient_trace < 0:
        raise ValueError("gradient_covariance trace must be nonnegative")
    update_trace = learning_rate ** 2 * gradient_trace
    temperature = sgld_temperature_for_update_trace(
        learning_rate=learning_rate,
        dimension=dimension,
        target_update_trace=update_trace,
    )
    return CovarianceMatch(
        gradient_covariance_trace=gradient_trace,
        update_covariance_trace=update_trace,
        target_sgld_update_covariance_trace=update_trace,
        temperature=temperature,
        dimension=dimension,
    )


class FullBatchTraceMatchedGD(SGLD):
    """Full-batch gradient update with isotropic noise matched to batch noise."""

    def __init__(
        self,
        *,
        learning_rate: float,
        population_size: int,
        target_update_covariance_trace: float,
        seed: int,
    ):
        if type(population_size) is not int or population_size < 1:
            raise ValueError("population_size must be a positive integer")
        if (not math.isfinite(target_update_covariance_trace)
                or target_update_covariance_trace < 0):
            raise ValueError("target_update_covariance_trace must be finite and nonnegative")
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        super().__init__(
            temperature=0,
            learning_rate=learning_rate,
            batch_size=population_size,
            seed=seed,
        )
        self.target_update_covariance_trace = target_update_covariance_trace
        self.population_size = population_size

    def step(self, x: np.ndarray, oracle: GradientOracle) -> StepResult:
        # This variant consumes a full batch and adds a fixed trace-matched
        # isotropic update, independent of the sampled mini-batch covariance.
        dimension = np.asarray(x).size
        temperature = sgld_temperature_for_update_trace(
            learning_rate=self.learning_rate,
            dimension=dimension,
            target_update_trace=self.target_update_covariance_trace,
        )
        self.temperature = temperature
        return super().step(x, oracle)


class SGDRelativeIsotropicNoise(SGD):
    """SGD plus isotropic noise proportional to mini-batch gradient trace."""

    def __init__(
        self,
        *,
        learning_rate: float,
        batch_size: int,
        seed: int,
        relative_intensity: float,
        intrinsic_update_covariance_trace: float,
        dimension: int,
    ):
        super().__init__(
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=seed,
        )
        if (not math.isfinite(relative_intensity)
                or relative_intensity < 0):
            raise ValueError("relative_intensity must be finite and nonnegative")
        if (not math.isfinite(intrinsic_update_covariance_trace)
                or intrinsic_update_covariance_trace < 0):
            raise ValueError("intrinsic_update_covariance_trace must be finite and nonnegative")
        if type(dimension) is not int or dimension < 1:
            raise ValueError("dimension must be a positive integer")
        self.relative_intensity = relative_intensity
        self.intrinsic_update_covariance_trace = intrinsic_update_covariance_trace
        self.dimension = dimension
        self._step_index = 0

    @property
    def hyperparameters(self) -> dict:
        return {
            **super().hyperparameters,
            "relative_intensity": self.relative_intensity,
            "intrinsic_update_covariance_trace":
                self.intrinsic_update_covariance_trace,
        }

    def _noise(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        target_trace = (
            self.relative_intensity
            * self.intrinsic_update_covariance_trace
        )
        variance = target_trace / x.size
        if variance == 0:
            return super()._noise(x)
        return self._noise_rng.normal(size=x.shape) * math.sqrt(variance), target_trace


class AnisotropicTraceMatchedNoise(SGD):
    """Additional Gaussian update with a validated positive semidefinite covariance."""

    def __init__(
        self,
        *,
        learning_rate: float,
        batch_size: int,
        seed: int,
        covariance: np.ndarray,
    ):
        super().__init__(
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=seed,
        )
        covariance = np.asarray(covariance, dtype=float)
        if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
            raise ValueError("covariance must be square")
        if not np.isfinite(covariance).all():
            raise ValueError("covariance must be finite")
        if not np.allclose(covariance, covariance.T, atol=1e-10, rtol=0):
            raise ValueError("covariance must be symmetric")
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues.min(initial=0) < -1e-10:
            raise ValueError("covariance must be positive semidefinite")
        self.covariance = covariance

    @property
    def hyperparameters(self) -> dict:
        return {
            **super().hyperparameters,
            "additional_noise_covariance_trace": float(np.trace(self.covariance)),
        }

    def _noise(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        if self.covariance.shape != (x.size, x.size):
            raise ValueError("noise covariance dimension must match state dimension")
        noise = self._noise_rng.multivariate_normal(
            mean=np.zeros(x.size),
            cov=self.covariance,
        )
        energy = float(np.trace(self.covariance))
        return noise, energy


def unstable_direction_covariance(
    ambient_covariance: np.ndarray,
    unstable_basis: np.ndarray,
    *,
    target_trace: float,
) -> np.ndarray:
    """Place trace-matched anisotropic noise in the declared unstable subspace."""
    covariance = np.asarray(ambient_covariance, dtype=float)
    basis = np.asarray(unstable_basis, dtype=float)
    if (covariance.ndim != 2
            or covariance.shape[0] != covariance.shape[1]
            or basis.ndim != 2
            or basis.shape[0] != covariance.shape[0]
            or not np.isfinite(covariance).all()
            or not np.isfinite(basis).all()):
        raise ValueError("ambient covariance and unstable basis are invalid")
    if not np.allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=1e-8, rtol=0):
        raise ValueError("unstable_basis must be orthonormal")
    if not np.isfinite(target_trace) or target_trace < 0:
        raise ValueError("target_trace must be finite and nonnegative")
    if target_trace == 0:
        return np.zeros_like(covariance)
    projected = basis @ basis.T
    trace = float(np.trace(projected))
    if trace <= 0:
        raise ValueError("unstable subspace must be nonempty")
    return target_trace * projected / trace
