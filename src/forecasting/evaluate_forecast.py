import argparse
import os
import pandas as pd
from src.utils import metrics
from . import baselines, features, lstm_model
from .blended_model import fit_predict_blended
from .paper_ensemble import fit_predict_paper_ensemble

PROCESSED_DIR = os.path.join("data", "processed")
RESULTS_DIR = "results"
HORIZONS = [1, 6, 24]
TRAIN_END = pd.Timestamp("2022-12-31 23:00")
REGION_NAMES = {"india": "India", "uk": "UK", "gb": "UK"}


def _load(region):
    path = os.path.join(PROCESSED_DIR, f"{region.lower()}_intensity.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run: python main.py clean")
    df = pd.read_csv(path, parse_dates=["timestamp"]).sort_values("timestamp")
    s = df.set_index("timestamp")["carbon_intensity"].astype(float)
    steps = s.index.to_series().diff().dropna().unique()
    if len(steps) != 1 or s.isna().any():
        raise ValueError(f"{path} has gaps. Run: python src\\data\\fix_gaps.py")
    return s


def split_point(ci):
    if ci.index[-1] > TRAIN_END + pd.Timedelta(days=90):
        return TRAIN_END
    return ci.index[int(0.8 * len(ci))]


def evaluate_region(region, use_lstm=True):
    ci = _load(region)
    train_end = split_point(ci)
    print(f"\n[{region}] {len(ci)} hours | train up to {train_end} | "
          f"test {(ci.index > train_end).sum()} hours")

    exogenous = features.load_exogenous(region, ci.index)
    include_lstm = use_lstm and lstm_model.available()
    if use_lstm and not include_lstm:
        print("    PyTorch not installed: paper ensemble will use XGBoost only")
    elif include_lstm:
        print("    training paper-aligned XGBoost/LSTM ensemble...")
    paper = fit_predict_paper_ensemble(
        ci,
        HORIZONS,
        train_end,
        exogenous=exogenous,
        use_lstm=include_lstm,
    )
    if paper is None:
        print("    XGBoost not installed: paper forecasting model skipped")

    rows = []
    for h in HORIZONS:
        preds = baselines.all_baselines(ci, h)
        blended = fit_predict_blended(ci, h, train_end)
        blend_metadata = {}
        if blended:
            selected_model, forecast, baseline_name, model_weight = blended
            preds["validation_tuned_blend"] = forecast
            blend_metadata = {
                "selected_model": selected_model,
                "blend_baseline": baseline_name,
                "model_weight": model_weight,
            }
        else:
            print("    no gradient-boosting library found; ML blend skipped")
        paper_metadata = {}
        if paper is not None:
            for model_name, model_predictions in paper["forecasts"].items():
                preds[model_name] = model_predictions[h]
            paper_metadata = paper["metadata"][h]

        frame = pd.DataFrame(preds)
        frame["y_true"] = ci.shift(-h)
        frame = frame[frame.index > train_end].dropna()      # same rows for every model
        for model in preds:
            sc = metrics.forecast_scores(frame["y_true"], frame[model])
            row = {"region": region, "horizon_h": h, "model": model,
                   "n_test": len(frame), **sc}
            if model == "validation_tuned_blend":
                row.update(blend_metadata)
            if model == "paper_ensemble":
                row.update(paper_metadata)
            rows.append(row)
    res = pd.DataFrame(rows)
    base = res[res.model == "persistence"].set_index("horizon_h")["MAE"]
    res["MAE_vs_persistence_%"] = (
        100 * (res["horizon_h"].map(base) - res["MAE"]) / res["horizon_h"].map(base))
    return res


def run(regions=None, use_lstm=True):
    if not regions:
        regions = ["India", "UK"]
    if isinstance(regions, str):
        regions = [regions]
    regions = [REGION_NAMES[str(r).strip().lower()] for r in regions]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    all_res = []
    for r in regions:
        res = evaluate_region(r, use_lstm)
        all_res.append(res)
        print(f"\n  MAE (gCO2/kWh), {r}:")
        print(res.pivot(index="model", columns="horizon_h", values="MAE").round(2).to_string())
    out = pd.concat(all_res, ignore_index=True)
    out.round(3).to_csv(os.path.join(RESULTS_DIR, "forecast_metrics.csv"), index=False)
    print(f"\nSaved: {RESULTS_DIR}/forecast_metrics.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="*", default=None)
    ap.add_argument("--no-lstm", action="store_true")
    args = ap.parse_args()
    run(args.regions, use_lstm=not args.no_lstm)