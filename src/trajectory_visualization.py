"""Plot 2-D saddle trajectories and first escape events."""

import argparse
import json
from pathlib import Path


def load_measurement_journal(run_dir):
    run_dir = Path(run_dir)
    path = run_dir / "saddle_measurements.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def plot_saddle_trajectory(run_dir, output, *, tangent_boundary=0.25,
                           transverse_boundary=0.10, c=0.25):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for trajectory plots") from exc

    run_dir = Path(run_dir)
    rows = load_measurement_journal(run_dir)
    states = [row for row in rows if row["kind"] == "state" and row["x"] is not None]
    if not states:
        raise ValueError("journal contains no finite states")

    u = [row["x"][0] for row in states]
    v = [row["x"][1] for row in states]

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    left.plot(u, v, "-o", markersize=2, linewidth=1, label="trajectory")
    left.axvline(tangent_boundary, color="orange", linestyle="--", label="tangent boundary")
    left.axvline(-tangent_boundary, color="orange", linestyle="--")
    manifold_v = [c * value * value for value in u]
    left.plot(u, manifold_v, "k:", linewidth=1, label="active manifold")
    left.scatter([u[0]], [v[0]], color="green", zorder=5, label="start")
    left.scatter([u[-1]], [v[-1]], color="red", zorder=5, label="final")
    left.set_xlabel("u")
    left.set_ylabel("v")
    left.set_title("2-D saddle trajectory")
    left.legend()
    left.grid(alpha=0.25)

    iterations = [row["iteration"] for row in states]
    objective = [row["objective"] for row in states]
    right.plot(iterations, objective, "-o", markersize=2)
    detections = [
        row for row in rows
        if row["kind"] == "first_detection"
    ]
    for detection in detections:
        iteration = detection["iteration"]
        right.axvline(iteration, linestyle="--", alpha=0.7,
                      label=detection["event_type"])
    right.set_xlabel("iteration")
    right.set_ylabel("objective")
    right.set_title("Objective and first detections")
    right.legend()
    right.grid(alpha=0.25)

    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    return output


def plot_run_collection(root, output, *, profile=None, method=None, limit=20):
    """Plot up to limit trajectories grouped by method and profile."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for trajectory plots") from exc
    root = Path(root)
    run_dirs = sorted({
        path.parent
        for path in root.rglob("saddle_measurements.jsonl")
    })
    if profile is not None:
        run_dirs = [
            run_dir for run_dir in run_dirs
            if profile in str(run_dir)
        ]
    selected = run_dirs[:limit]
    if not selected:
        raise ValueError("no saddle measurement journals found")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {}
    for run_dir in selected:
        rows = load_measurement_journal(run_dir)
        states = [
            row for row in rows
            if row["kind"] == "state" and row["x"] is not None
        ]
        if not states:
            continue
        config_path = run_dir / "config.json"
        run_method = "unknown"
        if config_path.is_file():
            metadata = json.loads(config_path.read_text(encoding="utf-8"))
            run_method = metadata["config"].get("method", "unknown")
        if method is not None and run_method != method:
            continue
        if run_method not in colors:
            colors[run_method] = len(colors)
        u = [row["x"][0] for row in states]
        v = [row["x"][1] for row in states]
        ax.plot(
            u,
            v,
            alpha=0.55,
            color=f"C{colors[run_method]}",
            label=run_method if run_method not in ax.get_legend_handles_labels()[1] else None,
        )
    ax.axvline(0.25, color="orange", linestyle="--", label="tangent boundary")
    ax.axvline(-0.25, color="orange", linestyle="--")
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.set_title("Paired 2-D trajectory collection")
    ax.grid(alpha=0.25)
    ax.legend()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--c", type=float, default=0.25)
    parser.add_argument("--collection", action="store_true")
    parser.add_argument("--method")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    if args.collection:
        print(plot_run_collection(
            args.run_dir,
            args.output,
            method=args.method,
            limit=args.limit,
        ))
    else:
        print(plot_saddle_trajectory(args.run_dir, args.output, c=args.c))


if __name__ == "__main__":
    main()
