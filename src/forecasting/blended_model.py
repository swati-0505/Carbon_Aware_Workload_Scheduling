import pandas as pd

from . import baselines, features

VALIDATION_DAYS = 90
BLEND_WEIGHTS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _model_candidates():
    candidates = []

    try:
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

        candidates.extend(
            [
                (
                    "extra_trees",
                    lambda: ExtraTreesRegressor(
                        n_estimators=350,
                        min_samples_leaf=2,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=0,
                    ),
                ),
                (
                    "random_forest",
                    lambda: RandomForestRegressor(
                        n_estimators=350,
                        min_samples_leaf=3,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=0,
                    ),
                ),
            ]
        )
    except ImportError:
        pass

    try:
        import lightgbm as lgb

        candidates.extend([
            (
                "lightgbm",
                lambda: lgb.LGBMRegressor(
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=0,
                    verbose=-1,
                ),
            ),
            (
                "lightgbm_l1",
                lambda: lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=400,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    random_state=0,
                    verbose=-1,
                ),
            ),
            (
                "lightgbm_regularized_l1",
                lambda: lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=700,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=30,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    random_state=0,
                    verbose=-1,
                ),
            ),
        ])
    except ImportError:
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
        except ImportError:
            pass
        else:
            candidates.extend([
            (
                "hist_gbm(sklearn)",
                lambda: HistGradientBoostingRegressor(
                    max_iter=400,
                    learning_rate=0.05,
                    random_state=0,
                ),
            )
            ])
    return candidates


def select_blend(y_true, model_predictions, baseline_predictions):
    """Choose a model, baseline and blend weight by MAE on validation data."""
    best = None
    for model_name, model_prediction in model_predictions.items():
        for baseline_name, baseline_prediction in baseline_predictions.items():
            aligned = pd.concat(
                [
                    y_true.rename("actual"),
                    model_prediction.rename("model"),
                    baseline_prediction.rename("baseline"),
                ],
                axis=1,
            ).dropna()
            if aligned.empty:
                continue

            for model_weight in BLEND_WEIGHTS:
                prediction = (
                    model_weight * aligned["model"]
                    + (1.0 - model_weight) * aligned["baseline"]
                )
                score = float((aligned["actual"] - prediction).abs().mean())
                candidate = (score, model_name, baseline_name, model_weight)
                if best is None or score < best[0]:
                    best = candidate

    if best is None:
        raise ValueError("No aligned validation forecasts are available")
    return best[1], best[2], best[3]


def fit_predict_blended(ci, horizon, train_end, prediction_index=None):
    """Select and fit a gradient-boosting/baseline blend using rolling validation."""
    candidates = _model_candidates()
    if not candidates:
        return None

    X, y = features.make_supervised(ci, horizon)
    latest_start = train_end - pd.Timedelta(days=VALIDATION_DAYS) + pd.Timedelta(hours=1)
    earlier_start = latest_start - pd.Timedelta(days=VALIDATION_DAYS)
    folds = [
        (earlier_start, latest_start - pd.Timedelta(hours=horizon + 1)),
        (latest_start, train_end - pd.Timedelta(hours=horizon)),
    ]
    baseline_series = baselines.all_baselines(ci, horizon)
    validation_truth = []
    validation_models = {name: [] for name, _ in candidates}
    validation_baselines = {name: [] for name in baseline_series}

    for start, end in folds:
        train_mask = X.index <= start - pd.Timedelta(hours=horizon + 1)
        validation_mask = (X.index >= start) & (X.index <= end)
        validation_index = X.index[validation_mask]
        if not train_mask.any() or validation_index.empty:
            continue

        validation_truth.append(y.loc[validation_index])
        for name in validation_baselines:
            validation_baselines[name].append(baseline_series[name].reindex(validation_index))

        for name, make_model in candidates:
            model = make_model()
            model.fit(X.loc[train_mask], y.loc[train_mask])
            prediction = pd.Series(
                model.predict(X.loc[validation_index]), index=validation_index
            )
            validation_models[name].append(prediction)

    if not validation_truth:
        raise ValueError(
            f"Not enough training history for rolling validation at horizon {horizon}h"
        )

    y_validation = pd.concat(validation_truth)
    model_validation = {
        name: pd.concat(parts) for name, parts in validation_models.items() if parts
    }
    baseline_validation = {
        name: pd.concat(parts) for name, parts in validation_baselines.items() if parts
    }
    model_name, baseline_name, model_weight = select_blend(
        y_validation, model_validation, baseline_validation
    )

    final_train = X.index <= train_end - pd.Timedelta(hours=horizon)
    if not final_train.any():
        raise ValueError(f"No training samples available at horizon {horizon}h")

    model = dict(candidates)[model_name]()
    model.fit(X.loc[final_train], y.loc[final_train])

    if prediction_index is None:
        prediction_index = X.index[X.index > train_end]
    prediction_index = pd.Index(prediction_index)
    prediction_features = features.make_features(ci, horizon).reindex(prediction_index)
    if prediction_features.empty or prediction_features.isna().any().any():
        raise ValueError("Requested forecast origins have missing feature values")

    model_prediction = pd.Series(
        model.predict(prediction_features), index=prediction_index
    )
    baseline_prediction = baseline_series[baseline_name].reindex(prediction_index)
    if baseline_prediction.isna().any():
        raise ValueError("Selected baseline is missing values for requested forecast origins")

    forecast = model_weight * model_prediction + (1.0 - model_weight) * baseline_prediction
    return model_name, forecast, baseline_name, model_weight
