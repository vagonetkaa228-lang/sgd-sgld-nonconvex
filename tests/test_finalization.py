import json

from src.finalization import (
    ABLATION_AXES,
    audit_runs,
    build_ablation_grid,
    build_available_report,
    build_reproducibility_manifest,
)


def test_ablation_grid_covers_declared_axes():
    grid = build_ablation_grid()
    assert set(row["ablation"] for row in grid) == set(ABLATION_AXES)
    assert len(grid) >= 80
    assert all(row["seed"] in (11, 23, 37, 53) for row in grid)


def test_reproducibility_manifest_repeats_key_runs():
    rows = build_reproducibility_manifest()
    assert len(rows) == 200
    assert all(row["paired_seed_repeat"] for row in rows)
    assert {(row["seed"], row["repetition"]) for row in rows} == {
        (11, 1), (11, 2), (23, 1), (23, 2),
        (37, 1), (37, 2), (53, 1), (53, 2),
    }


def test_cost_and_test_leakage_audit(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({
        "experiment_id": "test-run",
        "config": {
            "benchmark": "small_relu",
            "method": "SGD",
            "seed": 11,
            "heldout_policy": {"test_reused_for_selection": False},
        },
    }))
    (run_dir / "termination.json").write_text(json.dumps({
        "termination_reason": "step_limit",
        "component_cost": {
            "train": 100,
            "calibration": 20,
            "diagnostics": 10,
            "total": 130,
        },
    }))
    audit = audit_runs(tmp_path)
    assert len(audit) == 1
    assert audit[0]["cost_consistent"]
    assert not audit[0]["test_reused_for_selection"]


def test_available_report_is_empty_without_runs(tmp_path):
    assert build_available_report(tmp_path) == []
