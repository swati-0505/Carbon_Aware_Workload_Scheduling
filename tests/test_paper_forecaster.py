import numpy as np
import pandas as pd

from src.forecasting.lstm_model import prepare
from src.forecasting.paper_ensemble import softmax_inverse_mape_weights


def test_inverse_mape_softmax_weights_are_normalized_and_favor_lower_error():
    equal = softmax_inverse_mape_weights(5.0, 5.0)
    better_lstm = softmax_inverse_mape_weights(4.0, 8.0)

    assert equal == (0.5, 0.5)
    assert better_lstm[0] > better_lstm[1]
    assert sum(better_lstm) == 1.0


def test_lstm_prepare_uses_168_hour_windows_and_includes_exogenous_features():
    index = pd.date_range("2022-01-01", periods=300, freq="h")
    ci = pd.Series(100 + np.sin(np.arange(len(index)) / 12), index=index)
    exogenous = pd.DataFrame(
        {"wind_share": np.linspace(0.1, 0.8, len(index))},
        index=index,
    )

    data = prepare(
        ci,
        horizons=[1, 24],
        train_end=index[250],
        exogenous=exogenous,
    )

    assert data["X"].shape == (300 - 168 + 1, 168, 6)
    assert data["y"].shape == (300 - 168 + 1, 2)
    assert data["origin_time"][0] == index[167]
    assert data["origin_time"][-1] == index[-1]
    assert np.isnan(data["y"][-1]).any()
