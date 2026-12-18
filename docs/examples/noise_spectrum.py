"""Plot the eigenvalue spectrum from a saved noise covariance NPZ artifact."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("covariance", type=Path, help="Saved covariance_iteration_*.npz file")
    parser.add_argument("output", type=Path, help="Output image path, e.g. spectrum.png")
    args = parser.parse_args()

    with np.load(args.covariance, allow_pickle=False) as artifact:
        eigenvalues = np.asarray(artifact["eigenvalues"], dtype=float)
        iteration = int(artifact["iteration"])
    if eigenvalues.ndim != 1 or not np.isfinite(eigenvalues).all() or np.any(eigenvalues < 0):
        parser.error("The artifact must contain a finite, nonnegative eigenvalue vector")

    values = np.sort(eigenvalues)[::-1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots()
    axis.bar(np.arange(1, len(values) + 1), values)
    axis.set(
        title=f"Gradient-noise covariance spectrum (iteration {iteration})",
        xlabel="Eigenvalue index",
        ylabel="Eigenvalue",
    )
    figure.tight_layout()
    figure.savefig(args.output)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
