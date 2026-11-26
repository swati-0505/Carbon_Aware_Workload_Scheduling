import numpy as np
import pandas as pd

from . import features, lstm_model

VALIDATION_DAYS = 90
WEIGHT_TEMPERATURE = 0.9
LSTM_EPOCHS = 25
LSTM_TRAIN_STRIDE = 6


def softmax_inverse_mape_weights(lstm_mape, xgboost_mape, temperature=WEIGHT_TEMPERATURE):
    """Convert validation MAPE values to the paper's temperature-scaled weights."""
    errors = np.asarray([lstm_mape, xgboost_mape], dtype=float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Validation MAPE values must be finite and non-negative")
    if temperature <= 0:
        raise ValueError("Softmax temperature must be positive")

    logits = 1.0 / np.maximum(errors, 1e-8)
    logits /= temperature
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= weights.sum()
    return float(weights[0]), float(weights[1])


def _xgboost_factory():
    try:
        from xgboost import XGBRegressor
    except ImportError:
        return None

    return lambda: XGBRegressor(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=4,
        random_state=0,
        verbosity=0,
    )


def _mape(actual, prediction):
    actual = np.asarray(actual, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    return float(
        100.0
        * np.mean(
            np.abs(actual - prediction) / np.maximum(np.abs(actual), 1.0)
        )
    )


def fit_predict_paper_ensemble(
    ci,
    horizons,
    train_end,
    exogenous=None,
    prediction_index=None,
    use_lstm=True,
    verbose=False,
):
    """Fit the paper's XGBoost/LSTM ensemble with rolling-origin MAPE weights."""
    make_xgboost = _xgboost_factory()
    if make_xgboost is None:
        return None

    horizons = tuple(sorted({int(horizon) for horizon in horizons}))
    if not horizons or horizons[0] < 1:
        raise ValueError("At least one positive forecast horizon is required")
    use_lstm = use_lstm and lstm_model.available()
    lstm_horizons = tuple(range(1, max(horizons) + 1))

    latest_start = train_end - pd.Timedelta(days=VALIDATION_DAYS) + pd.Timedelta(hours=1)
    earlier_start = latest_start - pd.Timedelta(days=VALIDATION_DAYS)
    fold_starts = (earlier_start, latest_start)

    supervised = {
        horizon: features.make_supervised(ci, horizon, exogenous)
        for horizon in horizons
    }
    validation_truth = {horizon: [] for horizon in horizons}
    validation_xgboost = {horizon: [] for horizon in horizons}
    validation_lstm = {horizon: [] for horizon in horizons}

    for fold_number, fold_start in enumerate(fold_starts):
        fold_end = (
            latest_start - pd.Timedelta(hours=min(horizons) + 1)
            if fold_number == 0
            else train_end - pd.Timedelta(hours=min(horizons))
        )
        fold_prediction_index = ci.index[
            (ci.index >= fold_start) & (ci.index <= fold_end)
        ]
        lstm_predictions = {}
        if use_lstm and len(fold_prediction_index):
            lstm_predictions = lstm_model.fit_predict(
                ci,
                lstm_horizons,
                fold_start - pd.Timedelta(hours=1),
                epochs=LSTM_EPOCHS,
                batch_size=512,
                exogenous=exogenous,
                prediction_index=fold_prediction_index,
                verbose=verbose,
                patience=10,
                train_stride=LSTM_TRAIN_STRIDE,
            )

        for horizon in horizons:
            X, y = supervised[horizon]
            horizon_end = (
                latest_start - pd.Timedelta(hours=horizon + 1)
                if fold_number == 0
                else train_end - pd.Timedelta(hours=horizon)
            )
            train_mask = X.index <= fold_start - pd.Timedelta(hours=horizon + 1)
            validation_mask = (X.index >= fold_start) & (X.index <= horizon_end)
            validation_index = X.index[validation_mask]
            if not train_mask.any() or validation_index.empty:
                continue

            model = make_xgboost()
            model.fit(X.loc[train_mask], y.loc[train_mask])
            validation_truth[horizon].append(y.loc[validation_index])
            validation_xgboost[horizon].append(
                pd.Series(model.predict(X.loc[validation_index]), index=validation_index)
            )
            if use_lstm:
                validation_lstm[horizon].append(
                    lstm_predictions[horizon].reindex(validation_index)
                )

    if any(not validation_truth[horizon] for horizon in horizons):
        raise ValueError("Not enough training history for rolling-origin validation")

    if prediction_index is None:
        prediction_index = ci.index[ci.index > train_end]
    prediction_index = pd.DatetimeIndex(prediction_index)

    forecasts = {"xgboost": {}}
    if use_lstm:
        lstm_predictions = lstm_model.fit_predict(
            ci,
            lstm_horizons,
            train_end,
            epochs=LSTM_EPOCHS,
            batch_size=512,
            exogenous=exogenous,
            prediction_index=prediction_index,
            verbose=verbose,
            patience=10,
            train_stride=LSTM_TRAIN_STRIDE,
        )
        forecasts["lstm"] = {}
        forecasts["paper_ensemble"] = {}

    metadata = {}
    for horizon in horizons:
        X, y = supervised[horizon]
        validation_actual = pd.concat(validation_truth[horizon])
        validation_xgb = pd.concat(validation_xgboost[horizon]).reindex(
            validation_actual.index
        )
        xgb_mape = _mape(validation_actual, validation_xgb)

        final_train = X.index <= train_end - pd.Timedelta(hours=horizon)
        if not final_train.any():
            raise ValueError(f"No XGBoost training samples at horizon {horizon}h")
        model = make_xgboost()
        model.fit(X.loc[final_train], y.loc[final_train])

        prediction_features = features.make_features(ci, horizon, exogenous).reindex(
            prediction_index
        )
        if prediction_features.empty or prediction_features.isna().to_numpy().any():
            raise ValueError("Requested forecast origins have missing feature values")
        xgb_prediction = pd.Series(
            model.predict(prediction_features), index=prediction_index
        )
        forecasts["xgboost"][horizon] = xgb_prediction

        if use_lstm:
            validation_lstm_prediction = pd.concat(
                validation_lstm[horizon]
            ).reindex(validation_actual.index)
            lstm_mape = _mape(validation_actual, validation_lstm_prediction)
            lstm_weight, xgb_weight = softmax_inverse_mape_weights(
                lstm_mape, xgb_mape
            )
            lstm_prediction = lstm_predictions[horizon]
            forecasts["lstm"][horizon] = lstm_prediction
            forecasts["paper_ensemble"][horizon] = (
                lstm_weight * lstm_prediction + xgb_weight * xgb_prediction
            )
            metadata[horizon] = {
                "lstm_validation_mape": lstm_mape,
                "xgboost_validation_mape": xgb_mape,
                "lstm_weight": lstm_weight,
                "xgboost_weight": xgb_weight,
            }
        else:
            metadata[horizon] = {
                "xgboost_validation_mape": xgb_mape,
                "xgboost_weight": 1.0,
            }

    return {"forecasts": forecasts, "metadata": metadata}
