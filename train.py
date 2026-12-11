"""
train.py — trains and compares ML models on the processed data.

    python train.py

What it does
  A) "Summary" models  — one model per output (Tmax rise, ΔT, Q, h, Nu, ΔP, pumping power ...)
     Inputs : Fluid, Conc_pct_ww, Flow_lpm, C_rate
     Candidates: RSM (2nd-order polynomial), Gaussian Process, Random Forest,
                 Gradient Boosting, small Neural Network (ANN)
     Evaluation: Leave-One-Run-Out cross-validation on the training runs,
                 then a blind test on the validation runs (never seen in training).
  B) "Curve" models — predict temperature vs time during a discharge.
     Inputs : Fluid, Conc_pct_ww, Flow_lpm, C_rate, Time_min
     Candidates: Random Forest, Gradient Boosting, ANN, and a physics-shaped
                 curve model (see curve_model.py) that interpolates smoothly.
     Evaluation: GroupKFold by run (no rows from the same run in train and test).

Outputs in models/: *.joblib models, metrics.json, loo_predictions.csv, validation_predictions.csv
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneOut, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

import config as C
from curve_model import CurveParamGPR
from process_data import INPUT_COLS, TARGETS

warnings.filterwarnings("ignore")
LOG_TARGETS = {"dP_kPa", "Pump_W"}          # power-law physics -> model log(y)
CURVE_TARGETS = {
    "Tmax_rise_C": "Max cell temperature rise above ambient",
    "Tavg_rise_C": "Average cell temperature rise above ambient",
    "dT_cell_C": "Temperature difference across module (ΔT)",
}


def preprocessor(numeric):
    return ColumnTransformer([
        ("fluid", OneHotEncoder(categories=[C.FLUIDS], handle_unknown="ignore"), ["Fluid"]),
        ("num", StandardScaler(), numeric),
    ])


def candidates(numeric, n_features_after):
    gp_kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                 * RBF(length_scale=np.ones(n_features_after), length_scale_bounds=(1e-2, 1e3))
                 + WhiteKernel(1e-2, (1e-6, 1e1)))
    return {
        "RSM (polynomial)": Pipeline([("prep", preprocessor(numeric)),
                                      ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                      ("reg", Ridge(alpha=0.1))]),
        "Gaussian Process": Pipeline([("prep", preprocessor(numeric)),
                                      ("reg", GaussianProcessRegressor(kernel=gp_kernel, normalize_y=True,
                                                                       n_restarts_optimizer=2, random_state=0))]),
        "Random Forest": Pipeline([("prep", preprocessor(numeric)),
                                   ("reg", RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                                 random_state=0, n_jobs=1))]),
        "Gradient Boosting": Pipeline([("prep", preprocessor(numeric)),
                                       ("reg", GradientBoostingRegressor(n_estimators=300, max_depth=2,
                                                                         learning_rate=0.05, subsample=0.8,
                                                                         random_state=0))]),
        "Neural Network (ANN)": Pipeline([("prep", preprocessor(numeric)),
                                          ("reg", TransformedTargetRegressor(
                                              regressor=MLPRegressor(hidden_layer_sizes=(16, 16), solver="lbfgs",
                                                                     alpha=1e-2, max_iter=5000, random_state=0),
                                              transformer=StandardScaler()))]),
    }


def wrap_log(model, target):
    if target in LOG_TARGETS:
        return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)
    return model


def scores(y, p):
    return {"R2": round(float(r2_score(y, p)), 4),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 4),
            "MAE": round(float(mean_absolute_error(y, p)), 4)}


def grouped_importance(model, X, y):
    res = permutation_importance(model, X, y, n_repeats=15, random_state=0)
    imp = dict(zip(X.columns, res.importances_mean))
    total = sum(max(v, 0) for v in imp.values()) or 1.0
    return {k: round(max(v, 0) / total, 4) for k, v in imp.items()}


def train_summary_models(summary, metrics):
    train = summary[summary["Purpose"] == "Train"]
    valid = summary[summary["Purpose"] == "Validation"]
    numeric = ["Conc_pct_ww", "Flow_lpm", "C_rate"]
    n_after = len(C.FLUIDS) + len(numeric)
    loo_rows, val_rows = [], []

    for target, (label, unit) in TARGETS.items():
        tr = train.dropna(subset=[target])
        if len(tr) < 10:
            print(f"  [skip] {target}: only {len(tr)} runs with data")
            continue
        X, y = tr[INPUT_COLS], tr[target].values
        results, preds = {}, {}
        for name, mdl in candidates(numeric, n_after).items():
            mdl = wrap_log(mdl, target)
            p = cross_val_predict(mdl, X, y, cv=LeaveOneOut(), n_jobs=-1)
            results[name], preds[name] = scores(y, p), p
        best = min(results, key=lambda n: results[n]["RMSE"])
        final = wrap_log(candidates(numeric, n_after)[best], target).fit(X, y)
        joblib.dump(final, os.path.join(C.MODELS_DIR, f"summary__{target}.joblib"))

        for rid, a, p in zip(tr["Run_ID"], y, preds[best]):
            loo_rows.append({"target": target, "Run_ID": rid, "actual": a, "predicted": p})

        entry = {"label": label, "unit": unit, "best_model": best, "n_train_runs": int(len(tr)),
                 "loo_cv": results, "importance": grouped_importance(final, X, y)}
        vv = valid.dropna(subset=[target])
        if len(vv):
            vp = final.predict(vv[INPUT_COLS])
            entry["validation"] = scores(vv[target].values, vp) if len(vv) > 1 else None
            for (_, row), p in zip(vv.iterrows(), vp):
                val_rows.append({"target": target, "Run_ID": row["Run_ID"], "Fluid": row["Fluid"],
                                 "Conc_pct_ww": row["Conc_pct_ww"], "Flow_lpm": row["Flow_lpm"],
                                 "C_rate": row["C_rate"], "actual": row[target], "predicted": round(float(p), 4)})
        metrics["summary"][target] = entry
        r = results[best]
        print(f"  {target:15s} best = {best:22s} LOO R2={r['R2']:.3f}  RMSE={r['RMSE']:.3f} {unit}"
              + (f" | validation R2={entry['validation']['R2']:.3f}" if entry.get("validation") else ""))

    pd.DataFrame(loo_rows).to_csv(os.path.join(C.MODELS_DIR, "loo_predictions.csv"), index=False)
    pd.DataFrame(val_rows).to_csv(os.path.join(C.MODELS_DIR, "validation_predictions.csv"), index=False)


def train_curve_models(ts, metrics):
    train = ts[ts["Purpose"] == "Train"]
    valid = ts[ts["Purpose"] == "Validation"]
    numeric = ["Conc_pct_ww", "Flow_lpm", "C_rate", "Time_min"]
    cols = INPUT_COLS + ["Time_min"]
    n_after = len(C.FLUIDS) + len(numeric)
    n_splits = min(10, train["Run_ID"].nunique())

    for target, label in CURVE_TARGETS.items():
        tr = train.dropna(subset=[target])
        X, y, groups = tr[cols], tr[target].values, tr["Run_ID"].values
        cands = candidates(numeric, n_after)
        cands.pop("RSM (polynomial)")   # a quadratic can't follow a heating curve well
        cands.pop("Gaussian Process")   # too slow on ~1000 rows; the others handle this size well
        cands["Physics-shaped curve + GPR"] = CurveParamGPR(fluids=tuple(C.FLUIDS))
        results = {}
        for name, mdl in cands.items():
            p = cross_val_predict(mdl, X, y, cv=GroupKFold(n_splits=n_splits), groups=groups, n_jobs=-1)
            results[name] = scores(y, p)
        best = min(results, key=lambda n: results[n]["RMSE"])
        final = cands[best].fit(X, y)
        joblib.dump(final, os.path.join(C.MODELS_DIR, f"curve__{target}.joblib"))
        entry = {"label": label, "unit": "°C", "best_model": best, "cv_groupkfold": results}
        vv = valid.dropna(subset=[target])
        if len(vv):
            entry["validation"] = scores(vv[target].values, final.predict(vv[cols]))
        metrics["curve"][target] = entry
        r = results[best]
        print(f"  {target:15s} best = {best:22s} GroupKFold R2={r['R2']:.3f}  RMSE={r['RMSE']:.3f} °C"
              + (f" | validation R2={entry['validation']['R2']:.3f}" if entry.get("validation") else ""))


def main():
    t0 = time.time()
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    summary = pd.read_csv(os.path.join(C.PROCESSED_DIR, "run_summary.csv"))
    ts = pd.read_csv(os.path.join(C.PROCESSED_DIR, "timeseries.csv"))
    meta_path = os.path.join(C.PROCESSED_DIR, "meta.txt")
    data_type = open(meta_path).read().strip() if os.path.exists(meta_path) else "UNKNOWN"
    train = summary[summary["Purpose"] == "Train"] if len(summary) else summary
    if len(train) < 10:
        raise SystemExit(f"Only {len(train)} finished training runs found — need at least 10. "
                         "Mark finished runs as Done in Run_Log and run process_data.py again.")

    metrics = {
        "data_type": data_type,
        "trained_at": time.strftime("%Y-%m-%d %H:%M"),
        "n_train_runs": int(len(train)),
        "n_validation_runs": int((summary["Purpose"] == "Validation").sum()),
        "input_ranges": {
            "Flow_lpm": [float(train["Flow_lpm"].min()), float(train["Flow_lpm"].max())],
            "C_rate": [float(train["C_rate"].min()), float(train["C_rate"].max())],
            "Conc_pct_ww": {f: [float(g["Conc_pct_ww"].min()), float(g["Conc_pct_ww"].max())]
                            for f, g in train.groupby("Fluid")},
        },
        "summary": {}, "curve": {},
    }
    print(f"Data: {data_type} | {len(train)} training runs | {metrics['n_validation_runs']} validation runs")
    print("A) Summary models (Leave-One-Run-Out CV):")
    train_summary_models(summary, metrics)
    print(f"   ({time.time() - t0:.0f}s)")
    print("B) Temperature-curve models (GroupKFold by run):")
    train_curve_models(ts, metrics)
    with open(os.path.join(C.MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"Done in {time.time() - t0:.0f}s. Models + metrics.json saved in {C.MODELS_DIR}/")


if __name__ == "__main__":
    main()
