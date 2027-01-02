"""Train and evaluate the full model ladder; save every number to results/.

Author: Muhammad Umair Naveed

Run from the repository root:  python src/train_all.py
Splits are strictly time-based: train 2015-2018, validation 2019 (model
selection / ensemble weights / conformal calibration), test Jan-Apr 2020
(touched once, for reporting). No test-set tuning anywhere. Tabular models
learn the correction to the seasonal-naive anchor (lag 24h day-ahead,
lag 1h one-step) rather than the raw level, so load growth beyond the
training years does not cap tree ensembles.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "models"))

from evaluate import evaluate, interval_metrics, mape  # noqa: E402
from features import build_features, load_merged, split_masks, xy  # noqa: E402

SEED = 42
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)

metrics_rows: list[dict] = []
predictions: dict[str, pd.DataFrame] = {}


def record(model: str, framing: str, split: str, sub: pd.DataFrame, pred) -> dict:
    row = {"model": model, "framing": framing, "split": split}
    row.update(evaluate(sub["timestamp"], sub["load_mw"].to_numpy(), np.asarray(pred)))
    metrics_rows.append(row)
    print(f"{framing:9s} {model:28s} {split:10s} MAPE={row['mape']:.3f}% "
          f"MAE={row['mae_mw']:.0f}MW peakMAPE={row['peak_hour_mape']:.3f}% n={row['n']}")
    return row


def fit_predict(model, X_train, y_train, X_eval):
    model.fit(X_train, y_train)
    return model.predict(X_eval)


def run_framing(df_raw, framing: str):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import xgboost as xgb

    df, cols = build_features(df_raw, framing)
    masks = split_masks(df)
    data = {name: xy(df, cols, mask) for name, mask in masks.items()}
    (tr, X_tr, y_tr), (va, X_va, y_va), (te, X_te, y_te) = (
        data["train"], data["validation"], data["test"])
    preds_val, preds_test = {}, {}

    naive_col = "load_lag_24" if framing == "day_ahead" else "load_lag_1"
    # Models learn the correction to the seasonal-naive anchor, not the raw
    # level: tree ensembles cannot extrapolate load growth beyond the
    # training years, but they can learn weather/calendar corrections.
    y_tr_resid = y_tr - tr[naive_col]
    anchor_va, anchor_te = va[naive_col].to_numpy(), te[naive_col].to_numpy()
    for name, col in (("Seasonal naive (lag 24h)" if framing == "day_ahead"
                       else "Persistence (lag 1h)", naive_col),
                      ("Seasonal naive (lag 168h)", "load_lag_168")):
        preds_val[name] = va[col].to_numpy()
        preds_test[name] = te[col].to_numpy()

    models = {
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=700, learning_rate=0.05, max_depth=7, subsample=0.9,
            colsample_bytree=0.9, reg_lambda=1.0, n_jobs=-1, random_state=SEED),
    }
    # LightGBM: small documented tuning grid, selected on validation only.
    lgb_grid = [
        {"objective": "regression", "num_leaves": 31, "learning_rate": 0.05,
         "n_estimators": 800},
        {"objective": "mae", "num_leaves": 31, "learning_rate": 0.03,
         "n_estimators": 1500, "reg_lambda": 5.0},
        {"objective": "mae", "num_leaves": 63, "learning_rate": 0.03,
         "n_estimators": 1500, "reg_lambda": 5.0},
        {"objective": "huber", "num_leaves": 31, "learning_rate": 0.03,
         "n_estimators": 1500, "reg_lambda": 5.0},
    ]
    best_lgb, best_val_mape, grid_rows = None, np.inf, []
    for params in lgb_grid:
        candidate = lgb.LGBMRegressor(subsample=0.8, colsample_bytree=0.8,
                                      n_jobs=-1, random_state=SEED, verbose=-1, **params)
        pred = anchor_va + fit_predict(candidate, X_tr, y_tr_resid, X_va)
        score = mape(y_va, pred)
        grid_rows.append({**params, "validation_mape": score})
        print(f"  LightGBM grid {params} -> val MAPE {score:.3f}%")
        if score < best_val_mape:
            best_lgb, best_val_mape = candidate, score
    models["LightGBM"] = best_lgb
    pd.DataFrame(grid_rows).to_csv(RESULTS / f"lightgbm_tuning_{framing}.csv", index=False)

    fitted = {}
    for name, model in models.items():
        start = time.time()
        if name == "LightGBM":
            preds_val[name] = anchor_va + model.predict(X_va)
            preds_test[name] = anchor_te + model.predict(X_te)
        else:
            preds_val[name] = anchor_va + fit_predict(model, X_tr, y_tr_resid, X_va)
            preds_test[name] = anchor_te + model.predict(X_te)
        fitted[name] = model
        print(f"  {name} done in {time.time() - start:.1f}s")

    # MLP ensemble: three seeds/architectures averaged (validation-chosen).
    mlp_val, mlp_test = [], []
    for seed, hidden in ((42, (128, 64)), (7, (256, 128)), (123, (128,))):
        mlp = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=hidden, alpha=0.001, max_iter=80, random_state=seed))
        mlp_val.append(anchor_va + fit_predict(mlp, X_tr, y_tr_resid, X_va))
        mlp_test.append(anchor_te + mlp.predict(X_te))
    preds_val["MLP ensemble (deep)"] = np.mean(mlp_val, axis=0)
    preds_test["MLP ensemble (deep)"] = np.mean(mlp_test, axis=0)

    for name in preds_val:
        record(name, framing, "validation", va, preds_val[name])
        record(name, framing, "test", te, preds_test[name])

    if framing == "day_ahead":
        # Direct per-horizon LightGBM: one model per target hour.
        horizon_val = np.full(len(va), np.nan)
        horizon_test = np.full(len(te), np.nan)
        for hour in range(24):
            tr_h = tr["hour"] == hour
            model_h = lgb.LGBMRegressor(objective="mae", num_leaves=31,
                                        learning_rate=0.03, n_estimators=1000,
                                        reg_lambda=5.0,
                                        subsample=0.8, colsample_bytree=0.8,
                                        n_jobs=-1, random_state=SEED, verbose=-1)
            model_h.fit(X_tr[tr_h.to_numpy()], y_tr_resid[tr_h.to_numpy()])
            horizon_val[(va["hour"] == hour).to_numpy()] = \
                va.loc[va["hour"] == hour, "load_lag_24"].to_numpy() + model_h.predict(
                    X_va[(va["hour"] == hour).to_numpy()])
            horizon_test[(te["hour"] == hour).to_numpy()] = \
                te.loc[te["hour"] == hour, "load_lag_24"].to_numpy() + model_h.predict(
                    X_te[(te["hour"] == hour).to_numpy()])
        preds_val["LightGBM per-horizon"] = horizon_val
        preds_test["LightGBM per-horizon"] = horizon_test
        record("LightGBM per-horizon", framing, "validation", va, horizon_val)
        record("LightGBM per-horizon", framing, "test", te, horizon_test)

    return {"df": df, "cols": cols, "data": data, "preds_val": preds_val,
            "preds_test": preds_test, "fitted": fitted}


def lstm_day_ahead(df_raw):
    """Direct 24h LSTM: past 48h window + target-day static features."""
    from calendar_features import add_calendar_features
    from lstm_numpy import LSTMForecaster

    df = add_calendar_features(df_raw.copy())
    load_mean, load_std = df.loc[df["timestamp"] < "2019-01-01", "load_mw"].mean(), \
        df.loc[df["timestamp"] < "2019-01-01", "load_mw"].std()
    temp = df["weighted_no_karachi_temperature_c"]
    temp_mean, temp_std = temp[df["timestamp"] < "2019-01-01"].mean(), \
        temp[df["timestamp"] < "2019-01-01"].std()
    load_s = ((df["load_mw"] - load_mean) / load_std).to_numpy()
    temp_s = ((temp - temp_mean) / temp_std).to_numpy()
    hour_sin = np.sin(2 * np.pi * df["timestamp"].dt.hour / 24).to_numpy()
    window = 48
    X, S, Y, days = [], [], [], []
    df["date"] = df["timestamp"].dt.normalize()
    for date, group in df.groupby("date"):
        idx = group.index.to_numpy()
        if len(idx) != 24 or idx[0] < window:
            continue
        if group["load_mw"].isna().any() or (group["is_interpolated"] == 1).any() \
                or (group["is_spike_suspect"] == 1).any():
            continue
        past = slice(idx[0] - window, idx[0])
        if np.isnan(load_s[past]).any():
            continue
        X.append(np.column_stack([load_s[past], temp_s[past], hour_sin[past]]))
        S.append([temp_s[idx].mean(), temp_s[idx].max(),
                  group["is_holiday"].iloc[0], group["is_ramadan"].iloc[0],
                  group["is_eid_fitr"].iloc[0] + group["is_eid_adha"].iloc[0],
                  np.sin(2 * np.pi * date.dayofweek / 7),
                  np.cos(2 * np.pi * date.dayofweek / 7)])
        Y.append(load_s[idx])
        days.append(date)
    X, S, Y, days = np.array(X), np.array(S, dtype=float), np.array(Y), pd.DatetimeIndex(days)
    train = days < "2019-01-01"
    val = (days >= "2019-01-01") & (days < "2020-01-01")
    test = days >= "2020-01-01"
    model = LSTMForecaster(n_features=3, n_static=S.shape[1], hidden=48, seed=SEED)
    start = time.time()
    model.fit(X[train], S[train], Y[train], X[val], S[val], Y[val],
              epochs=60, batch=64, lr=0.003, patience=10)
    print(f"  LSTM trained {len(model.history)} epochs in {time.time() - start:.1f}s")
    pd.DataFrame(model.history).to_csv(RESULTS / "lstm_training_history.csv", index=False)
    out = {}
    for name, mask in (("validation", val), ("test", test)):
        pred = model.predict(X[mask], S[mask]) * load_std + load_mean
        actual = Y[mask] * load_std + load_mean
        stamps = pd.DatetimeIndex(
            [d + pd.Timedelta(hours=h) for d in days[mask] for h in range(24)])
        frame = pd.DataFrame({"timestamp": stamps, "load_mw": actual.ravel()})
        record("LSTM (NumPy)", "day_ahead", name, frame, pred.ravel())
        out[name] = (frame, pred.ravel())
    return out


def ensembles(day):
    va, te = day["data"]["validation"][0], day["data"]["test"][0]
    members = ["LightGBM", "XGBoost", "Random Forest", "MLP ensemble (deep)", "Ridge"]
    avg_val = np.mean([day["preds_val"][m] for m in members], axis=0)
    avg_test = np.mean([day["preds_test"][m] for m in members], axis=0)
    record("Ensemble average (5 models)", "day_ahead", "validation", va, avg_val)
    record("Ensemble average (5 models)", "day_ahead", "test", te, avg_test)
    from sklearn.linear_model import Ridge
    stack = Ridge(alpha=1.0, positive=True)
    stack.fit(np.column_stack([day["preds_val"][m] for m in members]),
              va["load_mw"].to_numpy())
    stack_test = stack.predict(np.column_stack([day["preds_test"][m] for m in members]))
    record("Ensemble stacking (Ridge on val)", "day_ahead", "test", te, stack_test)
    print("  stacking weights:", dict(zip(members, np.round(stack.coef_, 4))),
          "intercept", round(float(stack.intercept_), 1))
    return {"average_val": avg_val, "average_test": avg_test, "stack_test": stack_test,
            "stack_weights": dict(zip(members, [float(w) for w in stack.coef_]))}


def uncertainty(day):
    import lightgbm as lgb
    cols, data = day["cols"], day["data"]
    (tr, X_tr, y_tr), (va, X_va, y_va), (te, X_te, y_te) = (
        data["train"], data["validation"], data["test"])
    quantiles = {}
    for q in (0.1, 0.5, 0.9):
        model = lgb.LGBMRegressor(objective="quantile", alpha=q, num_leaves=63,
                                  learning_rate=0.03, n_estimators=1000,
                                  subsample=0.9, colsample_bytree=0.9, n_jobs=-1,
                                  random_state=SEED, verbose=-1)
        model.fit(X_tr, y_tr - tr["load_lag_24"])
        quantiles[q] = model
        model.booster_.save_model(str(ROOT / "models" / f"lightgbm_quantile_{int(q*100)}.txt"))
    rows = []
    for split, X, y in (("validation", X_va, y_va), ("test", X_te, y_te)):
        anchor = (va if split == "validation" else te)["load_lag_24"].to_numpy()
        lower = anchor + quantiles[0.1].predict(X)
        upper = anchor + quantiles[0.9].predict(X)
        rows.append({"split": split, "method": "quantile P10-P90",
                     **interval_metrics(y, lower, upper)})
    # Conformalised quantile regression: correction from validation only.
    va_anchor = va["load_lag_24"].to_numpy()
    va_lower = va_anchor + quantiles[0.1].predict(X_va)
    va_upper = va_anchor + quantiles[0.9].predict(X_va)
    scores = np.maximum(va_lower - y_va.to_numpy(), y_va.to_numpy() - va_upper)
    correction = float(np.quantile(scores, np.ceil((len(scores) + 1) * 0.8) / len(scores)))
    for split, X, y in (("validation", X_va, y_va), ("test", X_te, y_te)):
        anchor = (va if split == "validation" else te)["load_lag_24"].to_numpy()
        lower = anchor + quantiles[0.1].predict(X) - correction
        upper = anchor + quantiles[0.9].predict(X) + correction
        rows.append({"split": split, "method": "conformalised P10-P90",
                     **interval_metrics(y, lower, upper)})
    # Peak-hour coverage on test.
    te_anchor = te["load_lag_24"].to_numpy()
    te_lower = te_anchor + quantiles[0.1].predict(X_te) - correction
    te_upper = te_anchor + quantiles[0.9].predict(X_te) + correction
    peak_frame = pd.DataFrame({"ts": te["timestamp"], "y": y_te.to_numpy(),
                               "lo": te_lower, "hi": te_upper})
    peak_frame["date"] = peak_frame["ts"].dt.normalize()
    peaks = peak_frame.loc[peak_frame.groupby("date")["y"].idxmax()]
    rows.append({"split": "test (peak hour)", "method": "conformalised P10-P90",
                 **interval_metrics(peaks["y"], peaks["lo"], peaks["hi"])})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "uncertainty_metrics.csv", index=False)
    print(table.to_string(index=False))
    print(f"  conformal correction = {correction:.1f} MW")
    return {"correction_mw": correction, "table": rows,
            "test_lower": te_lower, "test_upper": te_upper,
            "test_median": te_anchor + quantiles[0.5].predict(X_te)}


def ablations(df_raw):
    import lightgbm as lgb
    from features import WEATHER_BASE
    variants = {
        "Full model": None,
        "No weather": [],
        "Lahore-only weather": ["lahore_temperature_c", "lahore_humidity_pct"],
        "Equal-weight weather": ["equal_weight_temperature_c",
                                 "equal_weight_humidity_pct",
                                 "equal_weight_apparent_temperature_c"],
        "Karachi-inclusive weighted weather": ["weighted_temperature_c",
                                               "weighted_humidity_pct",
                                               "weighted_apparent_temperature_c"],
    }
    rows = []
    for name, weather_cols in variants.items():
        df, cols = build_features(df_raw, "day_ahead", weather_cols=weather_cols)
        if weather_cols == []:
            cols = [c for c in cols if c not in
                    ("cooling_degree", "heating_degree", "temp_lag_24",
                     "temp_roll24_mean", "temp_x_hour_sin") + tuple(WEATHER_BASE)]
        masks = split_masks(df)
        tr_sub, X_tr, y_tr = xy(df, cols, masks["train"])
        va, X_va, y_va = xy(df, cols, masks["validation"])
        te, X_te, y_te = xy(df, cols, masks["test"])
        model = lgb.LGBMRegressor(objective="mae", num_leaves=31,
                                  learning_rate=0.03, n_estimators=1500,
                                  reg_lambda=5.0,
                                  subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                  random_state=SEED, verbose=-1)
        model.fit(X_tr, y_tr - tr_sub["load_lag_24"])
        for split, sub, X in (("validation", va, X_va), ("test", te, X_te)):
            row = {"variant": name, "split": split}
            row.update(evaluate(sub["timestamp"], sub["load_mw"].to_numpy(),
                                sub["load_lag_24"].to_numpy() + model.predict(X)))
            rows.append(row)
            print(f"  ablation {name:38s} {split:10s} MAPE={row['mape']:.3f}%")
    # No-calendar and no-lags variants share the full feature frame.
    df, cols = build_features(df_raw, "day_ahead")
    from calendar_features import CALENDAR_COLUMNS
    extra = {
        "No calendar/Ramadan": [c for c in cols if c not in CALENDAR_COLUMNS],
        "No load lags": [c for c in cols if not c.startswith("load_")],
    }
    masks = split_masks(df)
    for name, use_cols in extra.items():
        tr_sub, X_tr, y_tr = xy(df, use_cols, masks["train"])
        va, X_va, y_va = xy(df, use_cols, masks["validation"])
        te, X_te, y_te = xy(df, use_cols, masks["test"])
        model = lgb.LGBMRegressor(objective="mae", num_leaves=31,
                                  learning_rate=0.03, n_estimators=1500,
                                  reg_lambda=5.0,
                                  subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                  random_state=SEED, verbose=-1)
        model.fit(X_tr, y_tr - tr_sub["load_lag_24"])
        for split, sub, X in (("validation", va, X_va), ("test", te, X_te)):
            row = {"variant": name, "split": split}
            row.update(evaluate(sub["timestamp"], sub["load_mw"].to_numpy(),
                                sub["load_lag_24"].to_numpy() + model.predict(X)))
            rows.append(row)
            print(f"  ablation {name:38s} {split:10s} MAPE={row['mape']:.3f}%")
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "ablations.csv", index=False)
    return table


def main():
    df_raw = load_merged(str(ROOT))
    print(f"merged rows={len(df_raw)}")
    day = run_framing(df_raw, "day_ahead")
    one = run_framing(df_raw, "one_step")
    lstm = lstm_day_ahead(df_raw)
    ens = ensembles(day)
    unc = uncertainty(day)
    abl = ablations(df_raw)

    # Save the deployable day-ahead LightGBM + feature contract for the API.
    day["fitted"]["LightGBM"].booster_.save_model(str(ROOT / "models" / "lightgbm_day_ahead.txt"))
    (ROOT / "models" / "feature_columns.json").write_text(json.dumps(
        {"day_ahead_features": day["cols"], "conformal_correction_mw": unc["correction_mw"],
         "author": "Muhammad Umair Naveed"}, indent=2))

    # Test predictions file (best single model + ensemble + bands).
    te = day["data"]["test"][0]
    pred_frame = pd.DataFrame({
        "timestamp": te["timestamp"], "actual_mw": te["load_mw"].to_numpy(),
        "lightgbm_mw": day["preds_test"]["LightGBM"],
        "ensemble_average_mw": ens["average_test"],
        "p10_mw": unc["test_lower"], "p50_mw": unc["test_median"],
        "p90_mw": unc["test_upper"]})
    pred_frame.to_csv(RESULTS / "test_predictions_day_ahead.csv", index=False)

    # Per-hour (per-horizon) errors for the best single model.
    hourly = pred_frame.copy()
    hourly["hour"] = hourly["timestamp"].dt.hour
    hourly["ape"] = (hourly["actual_mw"] - hourly["lightgbm_mw"]).abs() / hourly["actual_mw"] * 100
    per_hour = hourly.groupby("hour").agg(mape=("ape", "mean"),
                                          mae_mw=("actual_mw", lambda s: np.nan)).reset_index()
    per_hour["mae_mw"] = hourly.groupby("hour").apply(
        lambda g: (g["actual_mw"] - g["lightgbm_mw"]).abs().mean(), include_groups=False).values
    per_hour.to_csv(RESULTS / "per_horizon_metrics.csv", index=False)

    # Monthly validation backtest + worst test days.
    va = day["data"]["validation"][0]
    monthly = pd.DataFrame({"timestamp": va["timestamp"], "actual": va["load_mw"].to_numpy(),
                            "pred": day["preds_val"]["LightGBM"]})
    monthly["month"] = monthly["timestamp"].dt.to_period("M").astype(str)
    monthly["ape"] = (monthly["actual"] - monthly["pred"]).abs() / monthly["actual"] * 100
    monthly.groupby("month")["ape"].mean().rename("mape").reset_index().to_csv(
        RESULTS / "monthly_validation_mape.csv", index=False)
    worst = pred_frame.copy()
    worst["date"] = worst["timestamp"].dt.normalize()
    worst["ape"] = (worst["actual_mw"] - worst["lightgbm_mw"]).abs() / worst["actual_mw"] * 100
    worst.groupby("date")["ape"].mean().sort_values(ascending=False).head(20) \
        .rename("mape").reset_index().to_csv(RESULTS / "worst_test_days.csv", index=False)

    # Feature importance (LightGBM gain).
    booster = day["fitted"]["LightGBM"].booster_
    importance = pd.DataFrame({"feature": day["cols"],
                               "gain": booster.feature_importance(importance_type="gain")})
    importance.sort_values("gain", ascending=False).to_csv(
        RESULTS / "feature_importance.csv", index=False)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    summary = {"author": "Muhammad Umair Naveed", "seed": SEED,
               "stack_weights": ens["stack_weights"],
               "conformal_correction_mw": unc["correction_mw"]}
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n", metrics.to_string(index=False))


if __name__ == "__main__":
    main()
