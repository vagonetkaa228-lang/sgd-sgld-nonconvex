import json
from pathlib import Path

import pytest

from src.experiment_protocol import FormalEscapeRegion
from src.paired_main_series import build_main_series
from src.statistical_inference import (
    censor_summary,
    holm_adjust,
    paired_effect_size,
)


def test_smooth_and_nonsmooth_escape_regions():
    smooth = FormalEscapeRegion(
        profile="smooth_quartic_saddle",
        tangent_boundary=0.25,
        transverse_boundary=0.10,
        objective_delta=0.02,
        strict_saddle_proxy=True,
    )
    nonsmooth = FormalEscapeRegion(
        profile="nonsmooth_active_manifold",
        tangent_boundary=0.25,
        transverse_boundary=0.10,
        objective_delta=0.02,
        strict_saddle_proxy=True,
    )
    assert smooth.classify(0.24, 0.05) == ("inside", None)
    assert smooth.classify(0.25, 0.05) == ("outside", "tangent")
    assert nonsmooth.classify(0.24, 0.20, c=0.25) == ("outside", "transverse")


def test_paired_main_series_has_exactly_2430_runs():
    import yaml
    spec = yaml.safe_load(
        Path("configs/final_experiment_grid.yaml").read_text(encoding="utf-8")
    )
    rows = build_main_series(spec)
    assert len(rows) == 2430
    assert len({
        (row["study"], row["learning_rate"], row["batch_size"], row["seed"])
        for row in rows
    }) == 270


def test_paired_effect_size_and_holm_correction():
    left = {11: 1.0, 23: 1.2, 37: 1.1}
    right = {11: 1.3, 23: 1.4, 37: 1.5}
    effect = paired_effect_size(left, right)
    assert effect["pair_count"] == 3
    assert effect["cohen_dz"] > 0
    adjusted = holm_adjust([0.01, 0.04, 0.20])
    assert adjusted == pytest.approx([0.03, 0.08, 0.20])


def test_censor_summary(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({
        "config": {
            "benchmark": "small_relu",
            "method": "SGD",
            "seed": 11,
        }
    }))
    (run_dir / "termination.json").write_text(json.dumps({
        "termination_reason": "step_limit",
        "productive_exit": {"event_observed": False},
    }))
    result = censor_summary(tmp_path)
    assert result[0]["step_limit"] == 1
    assert result[0]["total_runs"] == 1
