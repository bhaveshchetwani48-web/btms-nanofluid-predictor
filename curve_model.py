"""
curve_model.py — physics-shaped model for temperature-vs-time curves.

Every measured run is first summarised by 4 numbers by fitting
    y(t) = y0 + A·(1 − exp(−t/τ)) + B·(t / t_end)³
  y0  : starting offset
  A   : how far it heats up (first-order heating towards steady state)
  τ   : thermal time constant (min)
  B   : extra heating near the end of discharge (internal resistance rises)
  t_end = 60 / C-rate (nominal discharge time)

Then a Gaussian Process learns how (y0, A, log τ, B) depend on coolant, concentration,
flow rate and C-rate. Because the curve shape is built in, it interpolates smoothly to
untested C-rates / flow rates (tree models can't — they jump between tested levels).
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

KEYS = ["Fluid", "Conc_pct_ww", "Flow_lpm", "C_rate"]
NUMERIC = ["Conc_pct_ww", "Flow_lpm", "C_rate"]


def shape(t, y0, a, tau, b, t_end):
    return y0 + a * (1 - np.exp(-t / tau)) + b * (t / t_end) ** 3


def fit_params(t, y, t_end, end_term=True):
    t, y = np.asarray(t, float), np.asarray(y, float)
    p0 = [y[0], max(y.max() - y[0], 0.1), 15.0, 0.0]
    lim = 50 if end_term else 1e-9
    bounds = ([-5, 0, 0.5, -lim], [5, 100, 300, lim])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            p, _ = curve_fit(lambda tt, y0, a, tau, b: shape(tt, y0, a, tau, b, t_end), t, y,
                             p0=p0, bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError):
            p = p0
    return p


class CurveParamGPR(BaseEstimator, RegressorMixin):
    def __init__(self, fluids=("Water", "CuO", "Al2O3"), end_term=True):
        self.fluids = fluids
        self.end_term = end_term

    def _gpr(self):
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(len(self.fluids) + len(NUMERIC)), (1e-2, 1e3))
                  + WhiteKernel(1e-2, (1e-6, 1e1)))
        return Pipeline([
            ("prep", ColumnTransformer([
                ("fluid", OneHotEncoder(categories=[list(self.fluids)], handle_unknown="ignore"), ["Fluid"]),
                ("num", StandardScaler(), NUMERIC)])),
            ("reg", GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=0)),
        ])

    def fit(self, X, y):
        df = X[KEYS + ["Time_min"]].copy()
        df["y"] = np.asarray(y, float)
        rows = []
        for key, g in df.groupby(KEYS):
            t_end = 60.0 / key[3]
            y0, a, tau, b = fit_params(g["Time_min"], g["y"], t_end, self.end_term)
            rows.append(dict(zip(KEYS, key), y0=y0, a=a, logtau=np.log(tau), b=b))
        P = pd.DataFrame(rows)
        self.models_ = {k: self._gpr().fit(P[KEYS], P[k]) for k in ["y0", "a", "logtau", "b"]}
        self.params_table_ = P
        return self

    def predict(self, X):
        Xk = X[KEYS]
        p = {k: m.predict(Xk) for k, m in self.models_.items()}
        t = X["Time_min"].to_numpy(float)
        t_end = 60.0 / X["C_rate"].to_numpy(float)
        return shape(t, p["y0"], np.clip(p["a"], 0, None), np.exp(p["logtau"]), p["b"], t_end)
