"""Synthetic robust real-valued phase-retrieval benchmark."""

from dataclasses import dataclass

import numpy as np

from .optimizers import FiniteSumOracle, GradientEvaluation


@dataclass(frozen=True)
class PhaseRetrievalEvaluation:
    loss: float
    gradient: np.ndarray
    component_evals: int


@dataclass(frozen=True)
class RobustPhaseRetrievalData:
    dimension: int
    train_matrix: np.ndarray
    train_measurements: np.ndarray
    validation_matrix: np.ndarray
    validation_measurements: np.ndarray
    test_matrix: np.ndarray
    test_measurements: np.ndarray
    true_signal: np.ndarray
    outlier_mask_train: np.ndarray
    outlier_mask_test: np.ndarray


class RobustPhaseRetrievalBenchmark:
    """Real phase retrieval with |Ax| measurements and Huber robustness."""

    def __init__(
        self,
        *,
        dimension: int,
        train_samples: int,
        test_samples: int,
        seed: int,
        noise_scale: float = 0.02,
        outlier_fraction: float = 0.10,
        outlier_scale: float = 0.5,
        huber_delta: float = 0.10,
        validation_fraction: float = 0.20,
    ) -> None:
        if type(dimension) is not int or dimension < 2:
            raise ValueError("dimension must be an integer >= 2")
        if type(train_samples) is not int or train_samples < dimension:
            raise ValueError("train_samples must be an integer >= dimension")
        if type(test_samples) is not int or test_samples < 1:
            raise ValueError("test_samples must be a positive integer")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        values = (noise_scale, outlier_fraction, outlier_scale, huber_delta)
        if any(type(value) not in (int, float) or not np.isfinite(value) or value < 0
               for value in values):
            raise ValueError("noise, outlier and huber parameters must be finite and nonnegative")
        if outlier_fraction > 1:
            raise ValueError("outlier_fraction must be <= 1")
        if (type(validation_fraction) not in (int, float)
                or not np.isfinite(validation_fraction)
                or not 0 < validation_fraction < 1):
            raise ValueError("validation_fraction must be between zero and one")

        self.dimension = dimension
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.seed = seed
        self.noise_scale = float(noise_scale)
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_scale = float(outlier_scale)
        self.huber_delta = float(huber_delta)
        self.validation_fraction = float(validation_fraction)
        self.data = self.generate()
        self._finite_sum = FiniteSumOracle(
            len(self.data.train_matrix),
            lambda x, index: self.component_loss_and_gradient(x, index, split="train")[1],
        )

    @property
    def population_size(self) -> int:
        return len(self.data.train_matrix)

    def evaluate(
        self, x: np.ndarray, batch_size: int, rng: np.random.Generator
    ) -> GradientEvaluation:
        return self._finite_sum.evaluate(x, batch_size, rng)

    def gradient_covariance(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        """Exact covariance of a uniform-without-replacement batch mean."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError("x must be a finite vector with benchmark dimension")
        n = self.population_size
        if type(batch_size) is not int or not 1 <= batch_size <= n:
            raise ValueError("batch_size must be within the finite population")
        gradients = np.vstack([
            self.component_loss_and_gradient(x, index, split="train")[1]
            for index in range(n)
        ])
        centered = gradients - gradients.mean(axis=0)
        population_covariance = centered.T @ centered / n
        return ((n - batch_size) / (batch_size * (n - 1))) * population_covariance

    def gradient_covariance_trace(self, x: np.ndarray, batch_size: int) -> float:
        return float(np.trace(self.gradient_covariance(x, batch_size)))

    def generate(self) -> RobustPhaseRetrievalData:
        rng = np.random.default_rng(self.seed)
        true_signal = rng.normal(size=self.dimension)
        true_signal /= np.linalg.norm(true_signal)

        train_matrix = rng.normal(size=(self.train_samples, self.dimension))
        test_matrix = rng.normal(size=(self.test_samples, self.dimension))

        def measurements(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            clean = np.abs(matrix @ true_signal)
            normal_noise = rng.normal(0, self.noise_scale, size=clean.shape)
            count = int(round(self.outlier_fraction * clean.size))
            outlier_mask = np.zeros(clean.shape, dtype=bool)
            if count:
                indices = rng.choice(clean.size, size=count, replace=False)
                outlier_mask[indices] = True
            outliers = np.where(
                outlier_mask,
                rng.laplace(0, self.outlier_scale, size=clean.shape),
                0,
            )
            return clean + normal_noise + outliers, outlier_mask

        train_measurements, train_mask = measurements(train_matrix)
        test_measurements, test_mask = measurements(test_matrix)
        validation_count = max(
            1,
            min(
                int(round(self.validation_fraction * train_matrix.shape[0])),
                train_matrix.shape[0] - 1,
            ),
        )
        validation_indices = rng.choice(
            train_matrix.shape[0],
            size=validation_count,
            replace=False,
        )
        validation_set = set(map(int, validation_indices))
        calibration_mask = np.array([
            index not in validation_set
            for index in range(train_matrix.shape[0])
        ])
        calibration_matrix = train_matrix[calibration_mask]
        calibration_measurements = train_measurements[calibration_mask]
        validation_matrix = train_matrix[validation_indices]
        validation_measurements = train_measurements[validation_indices]
        return RobustPhaseRetrievalData(
            dimension=self.dimension,
            train_matrix=calibration_matrix,
            train_measurements=np.maximum(calibration_measurements, 0),
            validation_matrix=validation_matrix,
            validation_measurements=np.maximum(validation_measurements, 0),
            test_matrix=test_matrix,
            test_measurements=np.maximum(test_measurements, 0),
            true_signal=true_signal,
            outlier_mask_train=train_mask,
            outlier_mask_test=test_mask,
        )

    def huber(self, residual: float) -> float:
        absolute = abs(residual)
        if absolute <= self.huber_delta:
            return 0.5 * residual * residual
        return self.huber_delta * (absolute - 0.5 * self.huber_delta)

    def huber_derivative(self, residual: float) -> float:
        absolute = abs(residual)
        if absolute <= self.huber_delta:
            return residual
        return self.huber_delta * np.sign(residual)

    def component_loss_and_gradient(
        self, x: np.ndarray, index: int, *, split: str = "train"
    ) -> tuple[float, np.ndarray]:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError("x must be a finite vector with benchmark dimension")
        if split == "train":
            matrix, measurements = self.data.train_matrix, self.data.train_measurements
        elif split == "validation":
            matrix, measurements = self.data.validation_matrix, self.data.validation_measurements
        elif split == "test":
            matrix, measurements = self.data.test_matrix, self.data.test_measurements
        else:
            raise ValueError("split must be 'train' or 'test'")
        if type(index) is not int or not 0 <= index < len(measurements):
            raise IndexError("measurement index outside split")

        row = matrix[index]
        projected = float(row @ x)
        magnitude = abs(projected)
        residual = magnitude - float(measurements[index])
        loss = self.huber(residual)
        sign = 1.0 if projected > 0 else -1.0 if projected < 0 else 0.0
        gradient = self.huber_derivative(residual) * sign * row
        return float(loss), gradient

    def objective(self, x: np.ndarray, *, split: str = "train") -> float:
        x = np.asarray(x, dtype=float)
        if split == "train":
            matrix, measurements = self.data.train_matrix, self.data.train_measurements
        elif split == "validation":
            matrix, measurements = self.data.validation_matrix, self.data.validation_measurements
        elif split == "test":
            matrix, measurements = self.data.test_matrix, self.data.test_measurements
        else:
            raise ValueError("split must be 'train' or 'test'")
        residual = np.abs(matrix @ x) - measurements
        values = np.abs(residual)
        quadratic = values <= self.huber_delta
        losses = np.where(
            quadratic,
            0.5 * residual * residual,
            self.huber_delta * (values - 0.5 * self.huber_delta),
        )
        return float(np.mean(losses))

    def subgradient(self, x: np.ndarray, *, split: str = "train") -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if split == "train":
            matrix, measurements = self.data.train_matrix, self.data.train_measurements
        elif split == "validation":
            matrix, measurements = self.data.validation_matrix, self.data.validation_measurements
        elif split == "test":
            matrix, measurements = self.data.test_matrix, self.data.test_measurements
        else:
            raise ValueError("split must be 'train' or 'test'")
        projected = matrix @ x
        residual = np.abs(projected) - measurements
        derivative = np.asarray([
            self.huber_derivative(float(value)) for value in residual
        ])
        signs = np.where(projected > 0, 1, np.where(projected < 0, -1, 0))
        return np.mean((derivative * signs)[:, None] * matrix, axis=0)

    def recovery_error(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        if x.shape != (self.dimension,) or not np.isfinite(x).all():
            raise ValueError("x must be a finite vector with benchmark dimension")
        true = self.data.true_signal
        denominator = max(float(np.linalg.norm(true)), 1e-15)
        positive = np.linalg.norm(x - true) / denominator
        negative = np.linalg.norm(x + true) / denominator
        return float(min(positive, negative))

    def evaluation(self, x: np.ndarray) -> dict:
        train_loss = self.objective(x, split="train")
        validation_loss = self.objective(x, split="validation")
        test_loss = self.objective(x, split="test")
        recovery_error = self.recovery_error(x)
        return {
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "test_loss": test_loss,
            "generalization_gap": test_loss - train_loss,
            "recovery_error": recovery_error,
        }
