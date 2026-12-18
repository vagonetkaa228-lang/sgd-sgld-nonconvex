"""Validation-only calibration and rho transfer helpers."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class ValidationSplit:
    fraction: float
    seed: int

    def __post_init__(self):
        if not math.isfinite(self.fraction) or not 0 < self.fraction < 1:
            raise ValueError("fraction must be between zero and one")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    def indices(self, population_size: int) -> tuple[np.ndarray, np.ndarray]:
        if type(population_size) is not int or population_size < 2:
            raise ValueError("population_size must be at least two")
        rng = np.random.default_rng(self.seed)
        shuffled = rng.permutation(population_size)
        validation_size = max(1, int(round(population_size * self.fraction)))
        validation_size = min(validation_size, population_size - 1)
        validation = np.sort(shuffled[:validation_size])
        calibration = np.sort(shuffled[validation_size:])
        return calibration, validation


@dataclass(frozen=True)
class RhoTransferResult:
    source_batch_size: int
    target_batch_size: int
    source_rho: float
    target_rho: float
    transfer_quality_loss: float


def transfer_relative_rho(
    *,
    source_batch_size: int,
    target_batch_size: int,
    source_rho: float,
    source_validation_loss: float,
    target_validation_loss: float,
) -> RhoTransferResult:
    """Scale rho by the batch-gradient covariance trace ratio."""
    if source_batch_size < 1 or target_batch_size < 1:
        raise ValueError("batch sizes must be positive")
    if not np.isfinite(source_rho) or source_rho < 0:
        raise ValueError("source_rho must be finite and nonnegative")
    if not np.isfinite(source_validation_loss) or not np.isfinite(target_validation_loss):
        raise ValueError("validation losses must be finite")
    source_fraction = source_batch_size
    target_fraction = target_batch_size
    target_rho = source_rho * math.sqrt(source_fraction / target_fraction)
    return RhoTransferResult(
        source_batch_size=source_batch_size,
        target_batch_size=target_batch_size,
        source_rho=source_rho,
        target_rho=target_rho,
        transfer_quality_loss=abs(target_validation_loss - source_validation_loss),
    )
