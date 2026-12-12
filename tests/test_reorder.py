import numpy as np
import pytest

from src.reorder import (
    apply_interval_80,
    compute_4week_shortfall_buffer,
    compute_reorder_quantity,
    compute_residual_quantiles_80,
)


def test_residual_quantiles_and_apply_interval_80():
    # Residuals (actual - pred): -10, -5, 0, 5, 10, 20
    actuals = [90, 95, 100, 105, 110, 120]
    preds = [100, 100, 100, 100, 100, 100]
    q_low, q_high = compute_residual_quantiles_80(actuals, preds)

    assert q_low == pytest.approx(np.quantile([-10, -5, 0, 5, 10, 20], 0.10))
    assert q_high == pytest.approx(np.quantile([-10, -5, 0, 5, 10, 20], 0.90))

    low, high = apply_interval_80([2.0, 50.0], q_low, q_high)
    # 2.0 + (-7.5) clips to 0.0
    assert low[0] == 0.0
    assert high[0] == pytest.approx(2.0 + q_high)
    assert low[1] == pytest.approx(50.0 + q_low)
    assert high[1] == pytest.approx(50.0 + q_high)


def test_compute_4week_shortfall_buffer():
    window_actuals = [120.0, 90.0, 110.0, 130.0, 100.0, 150.0]
    window_preds = [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    # Shortfalls: [20, -10, 10, 30, 0, 50] -> 90th percentile = 40.0
    p90 = compute_4week_shortfall_buffer(window_actuals, window_preds, quantile=0.90)
    assert p90 == pytest.approx(40.0)

    # All over-forecasted (negative shortfalls) -> buffer floors at 0.0
    assert compute_4week_shortfall_buffer([80.0, 90.0], [100.0, 100.0]) == 0.0


def test_compute_reorder_quantity():
    # Reorder = max(0, 120 + 30 - 50) = 100
    assert compute_reorder_quantity(120.0, 30.0, 50.0) == pytest.approx(100.0)
    # Stock exceeds forecast + shortfall -> 0
    assert compute_reorder_quantity(120.0, 30.0, 200.0) == 0.0

    with pytest.raises(ValueError):
        compute_reorder_quantity(100.0, 10.0, -1.0)
