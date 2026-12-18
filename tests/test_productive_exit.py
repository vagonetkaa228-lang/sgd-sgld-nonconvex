from src.experiment_protocol import ProductiveExit


def test_productive_exit_requires_loss_improvement():
    rule = ProductiveExit(delta=0.02, post_escape_windows=(25, 100))
    assert rule.qualifies(initial_loss=1.0, current_loss=0.97)
    assert not rule.qualifies(initial_loss=1.0, current_loss=0.99)


def test_productive_exit_rejects_nan():
    rule = ProductiveExit(delta=0.01)
    assert not rule.qualifies(initial_loss=float("nan"), current_loss=0.5)
