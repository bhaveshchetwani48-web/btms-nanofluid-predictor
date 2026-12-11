"""
train.py — trains and compares ML models on the processed data.

    python train.py

What it does
  A) "Summary" models  — one model per output (Tmax rise, average cell rise, ΔT, Q, h, Nu, ΔP ...)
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
  C) Exergy — NOT learned directly (it amplifies thermocouple noise). It is calculated with
     exergy.exergy_from_predictions from the predicted coolant rise (Q = ṁ·cp·ΔT), average cell rise
     and ΔP, exactly as the website does (T0 = ambient, T_in = ambient + mean measured inlet offset).
     The leave-one-run-out predictions are used, and the result is compared with the MEASURED exergy
     of every run that has one -> metrics["exergy_derived"].

Hidden targets (HIDDEN_TARGETS) are modelled and saved but never shown on the website.

Outputs in models/: *.joblib models, metrics.json, loo_predictions.csv, validation_predictions.csv,
                    exergy_derived.csv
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
from exergy import EXERGY_OUTPUTS, exergy_from_predictions
from process_data import INPUT_COLS, TARGETS

warnings.filterwarnings("ignore")
LOG_TARGETS = {"dP_kPa", "Pump_W"}          # power-law physics -> model log(y)
HIDDEN_TARGETS = {"dP_kPa"}                 # modelled (needed for exergy) but not shown on the website
EXERGY_INPUTS = ["dT_coolant_C", "Tcell_avg_rise_C", "dP_kPa"]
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
                 "hidden": target in HIDDEN_TARGETS, "loo_cv": results, "importance": grouped_importance(final, X, y)}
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
    return pd.DataFrame(loo_rows), pd.DataFrame(val_rows)


def derive_exergy(summary, loo, val, metrics):
    """Exergy calculated from predicted outputs (as on the website) vs. measured exergy."""
    missing = [t for t in EXERGY_INPUTS if t not in metrics["summary"]]
    if missing:
        print(f"  [skip] exergy: no model for {', '.join(missing)}")
        return
    # coolant inlet sits slightly above room temperature (pump heat, reservoir); no input predicts it,
    # so use the mean offset. For each left-out run the offset is the mean of the OTHER training runs.
    tr = summary[summary["Purpose"] == "Train"]
    tr_off = (tr["T_in_C"] - tr["Ambient_C"]).dropna()
    offset = float(tr_off.mean())
    loo_offset = {rid: (tr_off.sum() - tr_off[i]) / (len(tr_off) - 1)
                  for i, rid in zip(tr_off.index, tr.loc[tr_off.index, "Run_ID"])}
    rows = []
    for split, preds in [("Train", loo), ("Validation", val)]:
        if not len(preds):
            continue
        wide = preds.pivot_table(index="Run_ID", columns="target", values="predicted")
        for _, run in summary[summary["Purpose"] == split].iterrows():
            if run["Run_ID"] not in wide.index:
                continue
            p = wide.loc[run["Run_ID"]]
            amb = run["Ambient_C"]
            off = loo_offset.get(run["Run_ID"], offset) if split == "Train" else offset
            # exactly what the website does
            d = exergy_from_predictions(run["Fluid"], run["Conc_pct_ww"], run["Flow_lpm"], amb,
                                        p.get("dT_coolant_C"), p.get("Tcell_avg_rise_C"), p.get("dP_kPa"), off)
            # diagnostic: same predictions, but each run's measured inlet temperature
            d_in = exergy_from_predictions(run["Fluid"], run["Conc_pct_ww"], run["Flow_lpm"], amb,
                                           p.get("dT_coolant_C"), p.get("Tcell_avg_rise_C"), p.get("dP_kPa"),
                                           run["T_in_C"] - amb)
            row = {"Run_ID": run["Run_ID"], "Purpose": split, **{k: run[k] for k in INPUT_COLS}}
            for t in EXERGY_OUTPUTS:
                row[f"{t}_measured"] = run[t]
                row[f"{t}_derived"] = d[t]
                row[f"{t}_derived_measured_Tin"] = d_in[t]
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(C.MODELS_DIR, "exergy_derived.csv"), index=False)

    out = {"method": "Calculated with exergy.exergy_from_predictions from the leave-one-run-out predictions of "
                     + ", ".join(EXERGY_INPUTS) + " (Q = m_dot*cp*dT), with T0 = ambient and "
                     "T_in = ambient + inlet_offset_C (as on the website). "
                     "Compared with measured exergy on runs where it exists.",
           "inlet_offset_C": round(offset, 4), "outputs": {}}
    print(f"  coolant inlet offset (mean T_in − ambient of training runs) = {offset:.3f} °C")
    for t, (label, unit) in EXERGY_OUTPUTS.items():
        entry = {"label": label, "unit": unit}
        for split, key in [("Train", "loo_cv"), ("Validation", "validation")]:
            ok = df[(df["Purpose"] == split) & df[f"{t}_measured"].notna() & df[f"{t}_derived"].notna()]
            if len(ok) > 1:
                entry[key] = {**scores(ok[f"{t}_measured"], ok[f"{t}_derived"]), "n_runs": int(len(ok))}
                if split == "Train":
                    entry["loo_cv_with_measured_T_in"] = scores(ok[f"{t}_measured"], ok[f"{t}_derived_measured_Tin"])
        out["outputs"][t] = entry
        cv, va = entry.get("loo_cv"), entry.get("validation")
        if cv:
            print(f"  {t:15s} derived vs measured: LOO R2={cv['R2']:.3f}  RMSE={cv['RMSE']:.3f} {unit} "
                  f"({cv['n_runs']} runs)" + (f" | validation R2={va['R2']:.3f} ({va['n_runs']} runs)" if va else "")
                  + f" | with measured T_in: R2={entry['loo_cv_with_measured_T_in']['R2']:.3f}")
    metrics["exergy_derived"] = out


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
    loo, val = train_summary_models(summary, metrics)
    print(f"   ({time.time() - t0:.0f}s)")
    print("C) Exergy calculated from predictions, compared with measured exergy:")
    derive_exergy(summary, loo, val, metrics)
    print("B) Temperature-curve models (GroupKFold by run):")
    train_curve_models(ts, metrics)
    with open(os.path.join(C.MODELS_DIR, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
    print(f"Done in {time.time() - t0:.0f}s. Models + metrics.json saved in {C.MODELS_DIR}/")


if __name__ == "__main__":
    main()
