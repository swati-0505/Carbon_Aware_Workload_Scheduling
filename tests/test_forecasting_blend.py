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
