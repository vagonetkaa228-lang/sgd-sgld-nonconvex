from pathlib import Path

import yaml

from src.final_grid import expand_final_grid, summarize_grid


def test_final_grid_expansion_is_paired_and_complete():
    spec = yaml.safe_load(
        Path("configs/final_experiment_grid.yaml").read_text(encoding="utf-8")
    )
    grid = expand_final_grid(spec)
    summary = summarize_grid(grid)
    assert summary["run_count"] > 0
    assert set(summary["by_method"]) == {
        "SGLD",
        "SGLD_EARLY_SCHEDULE",
        "SGD",
        "SGD_RELATIVE_ISOTROPIC",
        "SGD_ISOTROPIC_TRACE_MATCHED",
        "FULL_BATCH_TRACE_MATCHED",
    }
    assert set(summary["by_study"]) == {
        "smooth_2d_saddle",
        "nonsmooth_2d_saddle_c0",
        "nonsmooth_2d_saddle_c25",
        "robust_phase_retrieval",
        "small_relu",
    }
    for row in grid:
        assert row["seed"] in spec["seeds"]
        assert row["heldout_policy"]["calibration"] == "validation_only"
        assert row["heldout_policy"]["test_reused_for_selection"] is False
        assert row["component_budget"]["total"] == 10000
        assert row["productive_exit"]["post_escape_windows"] == [25, 100]
