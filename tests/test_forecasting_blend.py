import pandas as pd

from src.forecasting.blended_model import select_blend


def test_select_blend_uses_validation_error_to_choose_weight():
    actual = pd.Series([0.0, 10.0])
    model = pd.Series([2.0, 12.0])
    baselines = {
        "persistence": pd.Series([-2.0, 8.0]),
    }

    model_name, baseline_name, weight = select_blend(
        actual,
        {"lightgbm": model},
        baselines,
    )

    assert model_name == "lightgbm"
    assert baseline_name == "persistence"
    assert weight == 0.4


def test_select_blend_considers_moving_average_baseline():
    actual = pd.Series([10.0, 10.0])
    model = pd.Series([12.0, 12.0])
    baselines = {
        "persistence": pd.Series([11.0, 11.0]),
        "moving_average_24h": pd.Series([10.0, 10.0]),
    }

    model_name, baseline_name, weight = select_blend(
        actual,
        {"extra_trees": model},
        baselines,
    )

    assert model_name == "extra_trees"
    assert baseline_name == "moving_average_24h"
    assert weight == 0.0
