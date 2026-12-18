"""Small one-hidden-layer ReLU regression benchmark with a train/test split."""

from dataclasses import dataclass

import numpy as np

from .optimizers import FiniteSumOracle, GradientEvaluation


@dataclass(frozen=True)
class ReLUData:
    train_x: np.ndarray
    train_y: np.ndarray
    validation_x: np.ndarray
    validation_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    true_parameters: np.ndarray


class SmallReLUBenchmark:
    """NumPy implementation of y ~= b2 + ... ReLU network."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        hidden_depth: int = 1,
        train_samples: int,
        test_samples: int,
        seed: int,
        noise_scale: float = 0.05,
        outlier_fraction: float = 0.05,
        outlier_scale: float = 0.5,
        huber_delta: float = 0.10,
        validation_fraction: float = 0.20,
    ) -> None:
        if type(input_dim) is not int or input_dim < 1:
            raise ValueError("input_dim must be a positive integer")
        if type(hidden_dim) is not int or hidden_dim < 1:
            raise ValueError("hidden_dim must be a positive integer")
        if type(hidden_depth) is not int or hidden_depth < 1:
            raise ValueError("hidden_depth must be a positive integer")
        if type(train_samples) is not int or train_samples < 2:
            raise ValueError("train_samples must be at least 2")
        if type(test_samples) is not int or test_samples < 1:
            raise ValueError("test_samples must be positive")
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be nonnegative")
        for name, value in (
            ("noise_scale", noise_scale),
            ("outlier_fraction", outlier_fraction),
            ("outlier_scale", outlier_scale),
            ("huber_delta", huber_delta),
        ):
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if outlier_fraction > 1:
            raise ValueError("outlier_fraction must be <= 1")
        if (type(validation_fraction) not in (int,float)
                or not np.isfinite(validation_fraction)
                or not 0 < validation_fraction < 1):
            raise ValueError("validation_fraction must be between zero and one")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.hidden_depth = hidden_depth
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.seed = seed
        self.noise_scale = float(noise_scale)
        self.outlier_fraction = float(outlier_fraction)
        self.outlier_scale = float(outlier_scale)
        self.huber_delta = float(huber_delta)
        self.validation_fraction = float(validation_fraction)
        widths = [input_dim] + [hidden_dim] * hidden_depth
        self.parameter_dimension = sum(
            widths[index] * widths[index + 1] + widths[index + 1]
            for index in range(hidden_depth)
        ) + hidden_dim + 1
        self.data = self.generate()
        self._finite_sum = FiniteSumOracle(
            len(self.data.train_x),
            lambda x, index: self.component_loss_and_gradient(x, index)[1],
        )

    @property
    def population_size(self) -> int:
        return len(self.data.train_x)

    def generate(self) -> ReLUData:
        rng = np.random.default_rng(self.seed)
        widths = [self.input_dim] + [self.hidden_dim] * self.hidden_depth
        weights = []
        biases = []
        for index in range(self.hidden_depth):
            weights.append(rng.normal(0, 1, size=(widths[index], widths[index + 1])))
            biases.append(rng.normal(0, 0.1, size=widths[index + 1]))
        v = rng.normal(0, 0.5, size=self.hidden_dim)
        b2 = float(rng.normal(0, 0.1))
        true_parameters = self.pack_parameters(weights, biases, v, b2)

        train_x = rng.normal(size=(self.train_samples, self.input_dim))
        test_x = rng.normal(size=(self.test_samples, self.input_dim))
        validation_count = max(
            1,
            min(
                int(round(self.validation_fraction * train_x.shape[0])),
                train_x.shape[0] - 1,
            ),
        )
        validation_indices = rng.choice(
            train_x.shape[0],
            size=validation_count,
            replace=False,
        )
        validation_set = set(map(int, validation_indices))
        calibration_mask = np.array([
            index not in validation_set
            for index in range(train_x.shape[0])
        ])
        def targets(x):
            clean = x
            for weight, bias in zip(weights, biases):
                clean = np.maximum(clean @ weight + bias, 0)
            clean = clean @ v + b2
            noise = rng.normal(0, self.noise_scale, size=clean.shape)
            count = int(round(self.outlier_fraction * clean.size))
            mask = np.zeros(clean.shape, dtype=bool)
            if count:
                mask[rng.choice(clean.size, size=count, replace=False)] = True
            outliers = np.where(
                mask,
                rng.laplace(0, self.outlier_scale, size=clean.shape),
                0,
            )
            return clean + noise + outliers

        train_targets = targets(train_x)
        calibration_x = train_x[calibration_mask]
        calibration_y = train_targets[calibration_mask]
        validation_x = train_x[validation_indices]
        validation_y = train_targets[validation_indices]

        return ReLUData(
            train_x=calibration_x,
            train_y=calibration_y,
            validation_x=validation_x,
            validation_y=validation_y,
            test_x=test_x,
            test_y=targets(test_x),
            true_parameters=true_parameters,
        )

    def pack_parameters(self, weights, biases, v, b2) -> np.ndarray:
        values = []
        for weight, bias in zip(weights, biases):
            values.extend((np.asarray(weight).ravel(), np.asarray(bias).ravel()))
        values.extend((np.asarray(v).ravel(), [float(b2)]))
        return np.concatenate(values)

    def unpack_parameters(self, parameters: np.ndarray):
        parameters = np.asarray(parameters, dtype=float)
        if parameters.shape != (self.parameter_dimension,) or not np.isfinite(parameters).all():
            raise ValueError("parameters must be finite with benchmark dimension")
        offset = 0
        widths = [self.input_dim] + [self.hidden_dim] * self.hidden_depth
        weights = []
        biases = []
        for index in range(self.hidden_depth):
            weight_size = widths[index] * widths[index + 1]
            weights.append(parameters[offset:offset + weight_size].reshape(
                widths[index], widths[index + 1]
            ))
            offset += weight_size
            biases.append(parameters[offset:offset + widths[index + 1]].copy())
            offset += widths[index + 1]
        v = parameters[offset:offset + self.hidden_dim].copy()
        offset += self.hidden_dim
        b2 = parameters[offset]
        if self.hidden_depth == 1:
            return weights[0], biases[0], v, b2
        return weights, biases, v, b2

    def predict(self, parameters: np.ndarray, x: np.ndarray) -> np.ndarray:
        weights, biases, v, b2 = self._unpack_network(parameters)
        hidden = x
        for weight, bias in zip(weights, biases):
            hidden = np.maximum(hidden @ weight + bias, 0)
        return hidden @ v + b2

    def _unpack_network(self, parameters):
        unpacked = self.unpack_parameters(parameters)
        if self.hidden_depth == 1:
            w, b1, v, b2 = unpacked
            return [w], [b1], v, b2
        weights, biases, v, b2 = unpacked
        return weights, biases, v, b2

    def huber_derivative(self, residual: float) -> float:
        absolute = abs(residual)
        if absolute <= self.huber_delta:
            return residual
        return self.huber_delta * np.sign(residual)

    def huber(self, residual: float) -> float:
        absolute = abs(residual)
        if absolute <= self.huber_delta:
            return 0.5 * residual * residual
        return self.huber_delta * (absolute - 0.5 * self.huber_delta)

    def component_loss_and_gradient(
        self, parameters: np.ndarray, index: int
    ) -> tuple[float, np.ndarray]:
        weights, biases, v, b2 = self._unpack_network(parameters)
        x = self.data.train_x[index]
        activations = [x]
        preactivations = []
        hidden = x
        for weight, bias in zip(weights, biases):
            preactivation = hidden @ weight + bias
            preactivations.append(preactivation)
            hidden = np.maximum(preactivation, 0)
            activations.append(hidden)
        prediction = float(hidden @ v + b2)
        residual = prediction - float(self.data.train_y[index])
        loss = self.huber(residual)
        derivative = self.huber_derivative(residual)
        grad_v = derivative * activations[-1]
        grad_hidden = derivative * v
        grad_weights = [None] * self.hidden_depth
        grad_biases = [None] * self.hidden_depth
        for layer in range(self.hidden_depth - 1, -1, -1):
            mask = preactivations[layer] > 0
            grad_pre = grad_hidden * mask
            grad_weights[layer] = np.outer(
                activations[layer],
                grad_pre,
            )
            grad_biases[layer] = grad_pre.copy()
            if layer > 0:
                grad_hidden = weights[layer].dot(grad_pre)
        grad_b2 = derivative
        gradient = self.pack_parameters(
            grad_weights,
            grad_biases,
            grad_v,
            grad_b2,
        )
        return float(loss), gradient

    def evaluate(
        self, parameters: np.ndarray, batch_size: int, rng: np.random.Generator
    ) -> GradientEvaluation:
        return self._finite_sum.evaluate(parameters, batch_size, rng)

    def gradient_covariance(
        self, parameters: np.ndarray, batch_size: int
    ) -> np.ndarray:
        """Exact covariance of a uniform-without-replacement batch mean."""
        parameters = np.asarray(parameters, dtype=float)
        if (parameters.shape != (self.parameter_dimension,)
                or not np.isfinite(parameters).all()):
            raise ValueError("parameters must be finite with benchmark dimension")
        n = self.population_size
        if type(batch_size) is not int or not 1 <= batch_size <= n:
            raise ValueError("batch_size must be within the finite population")
        gradients = np.vstack([
            self.component_loss_and_gradient(parameters, index)[1]
            for index in range(n)
        ])
        centered = gradients - gradients.mean(axis=0)
        population_covariance = centered.T @ centered / n
        return ((n - batch_size) / (batch_size * (n - 1))) * population_covariance

    def objective(self, parameters: np.ndarray, *, split: str = "train") -> float:
        if split == "train":
            x, y = self.data.train_x, self.data.train_y
        elif split == "validation":
            x, y = self.data.validation_x, self.data.validation_y
        elif split == "test":
            x, y = self.data.test_x, self.data.test_y
        else:
            raise ValueError("split must be 'train' or 'test'")
        residual = self.predict(parameters, x) - y
        losses = np.asarray([self.huber(float(value)) for value in residual])
        return float(losses.mean())

    def recovery_error(self, parameters: np.ndarray) -> float:
        """Relative test-prediction error to the generated teacher network."""
        predictions = self.predict(parameters, self.data.test_x)
        teacher = self.predict(
            self.data.true_parameters,
            self.data.test_x,
        )
        scale = max(float(np.sqrt(np.mean(teacher * teacher))), 1e-12)
        return float(np.sqrt(np.mean((predictions - teacher) ** 2)) / scale)

    def evaluation(self, parameters: np.ndarray) -> dict:
        train_loss = self.objective(parameters, split="train")
        validation_loss = self.objective(parameters, split="validation")
        test_loss = self.objective(parameters, split="test")
        return {
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "test_loss": test_loss,
            "generalization_gap": test_loss - train_loss,
            "recovery_error": self.recovery_error(parameters),
        }
