import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WINDOW = 168
QUANTILES = (0.1, 0.5, 0.9)


def available():
    try:
        import torch
    except ImportError:
        return False
    return hasattr(torch, "nn")


def prepare(ci, horizons, train_end, window=WINDOW, exogenous=None):
    """Build 168-hour sequences, multi-horizon targets and causal feature scaling."""
    if not horizons:
        raise ValueError("At least one forecast horizon is required")
    if window < 1:
        raise ValueError("window must be at least one hour")

    values = ci.values.astype(float)
    index = ci.index
    training_values = values[index <= train_end]
    if not len(training_values):
        raise ValueError("No carbon-intensity values are available before train_end")
    mu = training_values.mean()
    sd = training_values.std()
    if not np.isfinite(sd) or sd == 0:
        raise ValueError("Carbon-intensity training values must have non-zero variance")
    scaled = (values - mu) / sd

    hour = index.hour.values
    day_of_week = index.dayofweek.values
    feature_columns = [
        scaled,
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * day_of_week / 7),
        np.cos(2 * np.pi * day_of_week / 7),
    ]

    if exogenous is not None and not exogenous.empty:
        aligned = exogenous.reindex(index)
        if aligned.isna().to_numpy().any():
            raise ValueError("Exogenous features must align with the carbon-intensity index")
        exogenous_values = aligned.to_numpy(dtype=float)
        training_mask = index <= train_end
        exogenous_mean = exogenous_values[training_mask].mean(axis=0)
        exogenous_std = exogenous_values[training_mask].std(axis=0)
        exogenous_std[~np.isfinite(exogenous_std) | (exogenous_std == 0)] = 1.0
        scaled_exogenous = (exogenous_values - exogenous_mean) / exogenous_std
        feature_columns.extend(scaled_exogenous.T)

    features = np.column_stack(feature_columns)
    n = len(values)
    if n < window:
        raise ValueError(f"Need at least {window} hourly values for an LSTM sequence")

    origins = np.arange(window - 1, n)
    windows = sliding_window_view(features, window, axis=0)
    X = windows.transpose(0, 2, 1).astype(np.float32)

    target_offsets = np.asarray(horizons, dtype=int)
    if np.any(target_offsets < 1):
        raise ValueError("Forecast horizons must be positive")
    target_positions = origins[:, None] + target_offsets[None, :]
    valid_targets = target_positions < n
    y = np.full(target_positions.shape, np.nan, dtype=np.float32)
    y[valid_targets] = scaled[target_positions[valid_targets]]

    origin_time = index[origins]
    max_horizon = int(target_offsets.max())
    train_mask = np.asarray(
        origin_time <= train_end - pd.Timedelta(hours=max_horizon)
    ) & np.isfinite(y).all(axis=1)
    test_mask = np.asarray(origin_time > train_end)
    return {
        "X": X,
        "y": y,
        "origin_time": origin_time,
        "train": train_mask,
        "test": test_mask,
        "mu": mu,
        "sd": sd,
    }


def fit_predict(
    ci,
    horizons,
    train_end,
    window=WINDOW,
    hidden=64,
    epochs=100,
    batch_size=512,
    lr=1e-3,
    seed=0,
    verbose=True,
    exogenous=None,
    prediction_index=None,
    patience=10,
    train_stride=4,
):
    """Train a quantile LSTM and return median forecasts indexed by origin time."""
    import torch
    import torch.nn as nn

    if train_stride < 1:
        raise ValueError("train_stride must be at least one")
    torch.manual_seed(seed)
    np.random.seed(seed)
    data = prepare(ci, horizons, train_end, window, exogenous)
    X_train = data["X"][data["train"]]
    y_train = data["y"][data["train"]]
    if len(X_train) < 2:
        raise ValueError("Not enough training sequences for an LSTM")

    n_validation = max(int(0.1 * len(X_train)), 1)
    if n_validation >= len(X_train):
        raise ValueError("Not enough training sequences after reserving validation data")
    X_validation = torch.as_tensor(X_train[-n_validation::train_stride])
    y_validation = torch.as_tensor(y_train[-n_validation::train_stride])
    X_train = torch.as_tensor(X_train[:-n_validation:train_stride])
    y_train = torch.as_tensor(y_train[:-n_validation:train_stride])

    class Net(nn.Module):
        def __init__(self, n_features, n_outputs, hidden_size):
            super().__init__()
            self.n_outputs = n_outputs
            self.first = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.second = nn.LSTM(hidden_size, 32, batch_first=True)
            self.dropout = nn.Dropout(0.2)
            self.head = nn.Linear(32, n_outputs * len(QUANTILES))

        def forward(self, x):
            sequence, _ = self.first(x)
            sequence = self.dropout(sequence)
            sequence, _ = self.second(sequence)
            output = self.dropout(sequence[:, -1, :])
            return self.head(output).reshape(-1, self.n_outputs, len(QUANTILES))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Net(X_train.shape[2], len(horizons), hidden).to(device)
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_validation = X_validation.to(device)
    y_validation = y_validation.to(device)
    quantiles = torch.tensor(QUANTILES, dtype=torch.float32, device=device).view(1, 1, -1)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    def quantile_loss(prediction, target):
        error = target.unsqueeze(-1) - prediction
        return torch.maximum(quantiles * error, (quantiles - 1) * error).mean()

    best_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(X_train), device=device)
        for start in range(0, len(X_train), batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = quantile_loss(net(X_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            validation_loss = quantile_loss(
                net(X_validation), y_validation
            ).item()
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {
                name: value.detach().clone()
                for name, value in net.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if verbose and (epoch + 1) % 5 == 0:
            print(
                f"      LSTM epoch {epoch + 1}/{epochs} "
                f"val quantile loss {validation_loss:.4f}"
            )
        if epochs_without_improvement >= patience:
            break

    if best_state is None:
        raise RuntimeError("LSTM training did not produce a valid validation checkpoint")
    net.load_state_dict(best_state)
    net.eval()

    origin_times = pd.DatetimeIndex(data["origin_time"])
    if prediction_index is None:
        prediction_index = origin_times[data["test"]]
    else:
        prediction_index = pd.DatetimeIndex(prediction_index)
        if not prediction_index.isin(origin_times).all():
            raise ValueError("Requested forecast origins are missing LSTM input windows")
        if not (prediction_index >= train_end).all():
            raise ValueError("LSTM forecast origins must be at or later than train_end")
    positions = origin_times.get_indexer(prediction_index)
    if np.any(positions < 0):
        raise ValueError("Requested forecast origins are missing LSTM input windows")

    with torch.no_grad():
        prediction = net(torch.as_tensor(data["X"][positions], device=device))
        median = prediction[:, :, 1].cpu().numpy()
    median = median * data["sd"] + data["mu"]
    return {
        horizon: pd.Series(median[:, j], index=prediction_index)
        for j, horizon in enumerate(horizons)
    }
