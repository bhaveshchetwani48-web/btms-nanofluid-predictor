"""
app.py — BTMS Nanofluid Predictor website (Streamlit).

Run locally:   streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config as C
from properties import correlation_props

st.set_page_config(page_title="BTMS Nanofluid Predictor", page_icon="🔋", layout="wide")

FLUID_COLORS = {"Water": "#5B8DEF", "CuO": "#D9822B", "SiO2": "#3BAF85"}
FLUID_NAMES = {"Water": "Water (base fluid)", "CuO": "CuO nanofluid", "SiO2": "Fused silica (SiO₂) nanofluid"}
INPUTS = ["Fluid", "Conc_pct_ww", "Flow_lpm", "C_rate"]
SHORT = {"Tmax_rise_C": "Max temp rise", "dT_cell_max_C": "Module ΔT", "dT_coolant_C": "Coolant temp rise",
         "Q_W": "Heat-transfer rate", "h_W_m2K": "Heat-transfer coeff. h", "Nu": "Nusselt number",
         "dP_kPa": "Pressure drop", "Pump_W": "Pumping power"}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
@st.cache_resource
def load_models():
    metrics = json.load(open(os.path.join(C.MODELS_DIR, "metrics.json"), encoding="utf-8"))
    summ = {t: joblib.load(os.path.join(C.MODELS_DIR, f"summary__{t}.joblib")) for t in metrics["summary"]}
    curve = {t: joblib.load(os.path.join(C.MODELS_DIR, f"curve__{t}.joblib")) for t in metrics["curve"]}
    return metrics, summ, curve


@st.cache_data
def load_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


if not os.path.exists(os.path.join(C.MODELS_DIR, "metrics.json")):
    st.error("No trained models found. Run `python process_data.py <excel>` and `python train.py` first.")
    st.stop()

METRICS, SUMMARY_MODELS, CURVE_MODELS = load_models()
RUNS = load_csv(os.path.join(C.PROCESSED_DIR, "run_summary.csv"))
TS = load_csv(os.path.join(C.PROCESSED_DIR, "timeseries.csv"))
LOO = load_csv(os.path.join(C.MODELS_DIR, "loo_predictions.csv"))
VAL = load_csv(os.path.join(C.MODELS_DIR, "validation_predictions.csv"))
RANGES = METRICS["input_ranges"]
IS_DEMO = METRICS.get("data_type") == "DEMO"


def rmse(target):
    e = METRICS["summary"][target]
    return e["loo_cv"][e["best_model"]]["RMSE"]


def predict(fluid, conc, flow, c_rate):
    X = pd.DataFrame([[fluid, conc, flow, c_rate]], columns=INPUTS)
    return {t: float(m.predict(X)[0]) for t, m in SUMMARY_MODELS.items()}


def predict_many(df):
    out = df.copy()
    for t, m in SUMMARY_MODELS.items():
        out[t] = m.predict(df[INPUTS])
    return out


def predict_curve(fluid, conc, flow, c_rate):
    t = np.linspace(0, C.discharge_minutes(c_rate), 60)
    X = pd.DataFrame({"Fluid": fluid, "Conc_pct_ww": conc, "Flow_lpm": flow, "C_rate": c_rate, "Time_min": t})
    out = pd.DataFrame({"Time_min": t})
    for tgt, m in CURVE_MODELS.items():
        out[tgt] = np.clip(m.predict(X), 0, None)
    return out


def range_warnings(fluid, conc, flow, c_rate):
    w = []
    lo, hi = RANGES["Flow_lpm"]
    if not lo - 1e-6 <= flow <= hi + 1e-6:
        w.append(f"flow rate {flow} lpm (tested {lo:g}–{hi:g})")
    lo, hi = RANGES["C_rate"]
    if not lo - 1e-6 <= c_rate <= hi + 1e-6:
        w.append(f"C-rate {c_rate} (tested {lo:g}–{hi:g})")
    if fluid in RANGES["Conc_pct_ww"]:
        lo, hi = RANGES["Conc_pct_ww"][fluid]
        if not lo - 1e-6 <= conc <= hi + 1e-6:
            w.append(f"concentration {conc}% (tested {lo:g}–{hi:g}%)")
    return w


def pec(pred, base, fluid, conc):
    """Performance evaluation criterion vs base fluid at the same flow rate:
    PEC = (Nu/Nu0) / (f/f0)^(1/3), with f/f0 = (ΔP/ΔP0)(ρ0/ρ) at equal velocity. >1 = worth it."""
    try:
        rho = correlation_props(fluid, conc)["rho"]
        rho0 = C.BASE_FLUID_PROPS["rho"]
        f_ratio = (pred["dP_kPa"] / base["dP_kPa"]) * (rho0 / rho)
        return (pred["Nu"] / base["Nu"]) / f_ratio ** (1 / 3)
    except (KeyError, ZeroDivisionError):
        return None


# ---------------------------------------------------------------------------
# Header + sidebar
# ---------------------------------------------------------------------------
st.title("🔋 BTMS Nanofluid Predictor")
st.caption("Serpentine-channel liquid cooling of a Li-ion battery module — CuO vs fused silica (SiO₂) nanofluids. "
           "Major project, Dept. of Mechanical Engineering, Dayalbagh Educational Institute.")
if IS_DEMO:
    st.warning("**Demo mode:** these models are trained on SYNTHETIC test data, not real measurements. "
               "Predictions only show how the app works.", icon="⚠️")

with st.sidebar:
    st.header("Operating condition")
    fluid = st.selectbox("Coolant", C.FLUIDS, format_func=lambda f: FLUID_NAMES.get(f, f))
    if fluid == C.BASE_FLUID:
        conc = 0.0
        st.caption("Base fluid → concentration = 0")
    else:
        lo, hi = RANGES["Conc_pct_ww"].get(fluid, [min(C.CONCENTRATIONS_PCT_WW), max(C.CONCENTRATIONS_PCT_WW)])
        conc = st.slider("Nanoparticle concentration (% w/w)", float(lo), float(hi), float((lo + hi) / 2), 0.5)
    flo, fhi = RANGES["Flow_lpm"]
    flow = st.slider("Coolant flow rate (L/min)", round(flo, 1), round(fhi, 1), 2.0, 0.1)
    clo, chi = RANGES["C_rate"]
    c_rate = st.slider("Battery discharge C-rate", float(clo), float(chi), 1.0, 0.05)
    ambient = st.number_input("Ambient temperature (°C)", 15.0, 45.0, 30.0, 0.5)
    st.divider()
    st.caption(f"Models trained on {METRICS['n_train_runs']} runs "
               f"({METRICS['data_type'].lower()} data), {METRICS['trained_at']}.")

warn = range_warnings(fluid, conc, flow, c_rate)
pred = predict(fluid, conc, flow, c_rate)
base = predict(C.BASE_FLUID, 0.0, flow, c_rate)

tab_pred, tab_curve, tab_opt, tab_perf, tab_data, tab_about = st.tabs(
    ["🔮 Predict", "📈 Temperature curve", "🎯 Best setting finder", "📊 Model accuracy", "🗂 Experimental data", "ℹ️ About"])

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
with tab_pred:
    if warn:
        st.error("Outside the tested range: " + "; ".join(warn) + ". The model cannot be trusted here.")
    st.subheader(f"{FLUID_NAMES.get(fluid, fluid)}"
                 + (f" · {conc:g}% w/w" if conc else "") + f" · {flow:g} L/min · {c_rate:g}C")

    tmax_abs = ambient + pred.get("Tmax_rise_C", np.nan)
    cards = [("Max battery temperature", f"{tmax_abs:.1f} °C", f"± {rmse('Tmax_rise_C'):.1f}", "Tmax_rise_C")]
    order = ["dT_cell_max_C", "dT_coolant_C", "Q_W", "h_W_m2K", "Nu", "dP_kPa", "Pump_W"]
    fmt = {"dT_cell_max_C": "{:.2f}", "dT_coolant_C": "{:.2f}", "Q_W": "{:.1f}", "h_W_m2K": "{:.0f}",
           "Nu": "{:.2f}", "dP_kPa": "{:.2f}", "Pump_W": "{:.3f}"}
    for t in order:
        if t in pred:
            e = METRICS["summary"][t]
            unit = "" if e["unit"] == "–" else f" {e['unit']}"
            cards.append((SHORT[t], fmt[t].format(pred[t]) + unit, "± " + fmt[t].format(rmse(t)), t))
    cols = st.columns(4)
    for i, (label, val, err, t) in enumerate(cards):
        with cols[i % 4]:
            st.metric(label, val, help=f"{METRICS['summary'][t]['label']}. Typical model error (cross-validated RMSE): {err}. "
                                       f"Model: {METRICS['summary'][t]['best_model']}")
            st.caption(f"typical error {err}")
    if tmax_abs > 45:
        st.warning(f"Predicted peak {tmax_abs:.1f} °C is above ~45 °C, the usual upper limit for Li-ion cells.")

    if fluid != C.BASE_FLUID:
        st.markdown("#### Compared with plain water at the same flow rate and C-rate")
        d = st.columns(4)
        d[0].metric("Max temperature rise", f"{pred['Tmax_rise_C']:.2f} °C",
                    f"{pred['Tmax_rise_C'] - base['Tmax_rise_C']:+.2f} °C vs water", delta_color="inverse")
        if "Nu" in pred:
            d[1].metric("Nusselt number", f"{pred['Nu']:.2f}", f"{(pred['Nu'] / base['Nu'] - 1) * 100:+.1f}%")
        if "dP_kPa" in pred:
            d[2].metric("Pressure drop", f"{pred['dP_kPa']:.2f} kPa",
                        f"{(pred['dP_kPa'] / base['dP_kPa'] - 1) * 100:+.1f}%", delta_color="inverse")
        p = pec(pred, base, fluid, conc)
        if p:
            d[3].metric("PEC (thermo-hydraulic)", f"{p:.3f}",
                        "worth the extra pumping" if p > 1 else "not worth it", delta_color="normal" if p > 1 else "inverse",
                        help="Performance Evaluation Criterion = (Nu/Nu₀)/(f/f₀)^(1/3). Above 1 means the heat-transfer "
                             "gain outweighs the extra friction.")

    st.markdown("#### All three coolants at this flow rate and C-rate")
    rows = []
    for f in C.FLUIDS:
        c_ = 0.0 if f == C.BASE_FLUID else (conc if fluid != C.BASE_FLUID else
                                             float(np.mean(RANGES["Conc_pct_ww"].get(f, [10, 10]))))
        pf = predict(f, c_, flow, c_rate)
        rows.append({"Coolant": f, "Conc": c_, **pf})
    comp = pd.DataFrame(rows)
    show = [t for t in ["Tmax_rise_C", "dT_cell_max_C", "Nu", "dP_kPa"] if t in comp]
    fig = make_subplots(rows=1, cols=len(show), subplot_titles=[
        f"{SHORT.get(t, t)} ({METRICS['summary'][t]['unit']})" for t in show])
    names = [f"{f} ({c:g}%)" if c else f for f, c in zip(comp["Coolant"], comp["Conc"])]
    for i, t in enumerate(show, start=1):
        fig.add_bar(x=names, y=comp[t], marker_color=[FLUID_COLORS.get(f) for f in comp["Coolant"]],
                    showlegend=False, row=1, col=i)
    fig.update_layout(height=340, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Temperature curve
# ---------------------------------------------------------------------------
with tab_curve:
    st.subheader("Predicted battery temperature during discharge")
    if not CURVE_MODELS:
        st.info("No curve models trained.")
    else:
        what = st.radio("Show", list(METRICS["curve"].keys()), horizontal=True,
                        format_func=lambda t: METRICS["curve"][t]["label"])
        compare = st.checkbox("Compare all three coolants", value=True)
        fig = go.Figure()
        fluids = C.FLUIDS if compare else [fluid]
        for f in fluids:
            c_ = 0.0 if f == C.BASE_FLUID else (conc if fluid != C.BASE_FLUID else
                                                 float(np.mean(RANGES["Conc_pct_ww"].get(f, [10, 10]))))
            cv = predict_curve(f, c_, flow, c_rate)
            y = cv[what] + (ambient if "rise" in what else 0)
            fig.add_scatter(x=cv["Time_min"], y=y, mode="lines", name=f"{f} ({c_:g}%)" if c_ else f,
                            line=dict(color=FLUID_COLORS.get(f), width=3 if f == fluid else 2))
        # overlay a matching measured run, if one exists
        if len(TS):
            m = TS[(TS["Fluid"] == fluid) & (np.isclose(TS["Conc_pct_ww"], conc)) &
                   (np.abs(TS["Flow_lpm"] - flow) < 0.15) & (np.isclose(TS["C_rate"], c_rate))]
            for rid, g in m.groupby("Run_ID"):
                y = g[what] + (ambient if "rise" in what else 0)
                fig.add_scatter(x=g["Time_min"], y=y, mode="markers", name=f"measured {rid}",
                                marker=dict(color=FLUID_COLORS.get(fluid), size=8, symbol="circle-open"))
        if "rise" in what:
            fig.add_hline(y=45, line_dash="dot", annotation_text="45 °C", line_color="gray")
        fig.update_layout(height=450, xaxis_title="Time from start of discharge (min)",
                          yaxis_title="°C", margin=dict(t=20), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
        e = METRICS["curve"][what]
        st.caption(f"Model: {e['best_model']} · typical error ± {e['cv_groupkfold'][e['best_model']]['RMSE']:.2f} °C "
                   "(cross-validated by run). Circles = measured run with these exact settings, if one exists.")

# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------
with tab_opt:
    st.subheader("Find the lowest-pumping-power setting that keeps the battery safe")
    st.caption("Searches every coolant, concentration and flow rate inside the tested range.")
    a, b, c = st.columns(3)
    oc = a.slider("Battery C-rate", float(clo), float(chi), float(c_rate), 0.05, key="opt_c")
    limit = b.number_input("Max allowed battery temperature (°C)", 25.0, 60.0, 40.0, 0.5)
    dlimit = c.number_input("Max allowed ΔT across module (°C)", 0.5, 15.0, 5.0, 0.5)
    grid = []
    for f in C.FLUIDS:
        concs = [0.0] if f == C.BASE_FLUID else list(np.arange(RANGES["Conc_pct_ww"][f][0],
                                                               RANGES["Conc_pct_ww"][f][1] + 1e-9, 1.0))
        for cc in concs:
            for q in np.arange(flo, fhi + 1e-9, 0.1):
                grid.append({"Fluid": f, "Conc_pct_ww": round(cc, 2), "Flow_lpm": round(q, 2), "C_rate": oc})
    G = predict_many(pd.DataFrame(grid))
    G["Tmax_C"] = ambient + G["Tmax_rise_C"]
    ok = (G["Tmax_C"] <= limit)
    if "dT_cell_max_C" in G:
        ok &= G["dT_cell_max_C"] <= dlimit
    G["Meets limits"] = np.where(ok, "yes", "no")
    feas = G[ok].sort_values("Pump_W" if "Pump_W" in G else "Flow_lpm")
    if len(feas):
        best = feas.iloc[0]
        st.success(f"**Best:** {FLUID_NAMES.get(best['Fluid'], best['Fluid'])}"
                   + (f" at {best['Conc_pct_ww']:g}% w/w" if best["Conc_pct_ww"] else "")
                   + f", {best['Flow_lpm']:g} L/min → peak {best['Tmax_C']:.1f} °C"
                   + (f", pumping power {best['Pump_W']:.3f} W" if "Pump_W" in best else ""))
    else:
        st.error("No setting in the tested range meets these limits. Relax the limits or lower the C-rate.")
    if "Pump_W" in G:
        fig = px.scatter(G, x="Pump_W", y="Tmax_C", color="Fluid", symbol="Meets limits",
                         color_discrete_map=FLUID_COLORS, symbol_map={"yes": "circle", "no": "x"},
                         hover_data=["Conc_pct_ww", "Flow_lpm"], log_x=True,
                         labels={"Pump_W": "Pumping power (W, log scale)", "Tmax_C": "Peak battery temperature (°C)"})
        fig.add_hline(y=limit, line_dash="dot", line_color="red")
        fig.update_layout(height=430, margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.caption("Bottom-left is best: cool battery, little pumping power. The red line is your temperature limit.")
    st.markdown("**Top 10 feasible settings**")
    cols_show = [c_ for c_ in ["Fluid", "Conc_pct_ww", "Flow_lpm", "Tmax_C", "dT_cell_max_C", "Nu", "dP_kPa", "Pump_W"]
                 if c_ in feas]
    st.dataframe(feas[cols_show].head(10).round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Model accuracy
# ---------------------------------------------------------------------------
with tab_perf:
    st.subheader("How accurate are the models?")
    st.markdown("Each output has its own model. Five model types were compared using **leave-one-run-out "
                "cross-validation**: train on all runs but one, predict the left-out run, repeat for every run. "
                "The model with the lowest error was kept. The **validation runs** were never used in training — "
                "they are a blind test at in-between settings.")
    rows = []
    for t, e in METRICS["summary"].items():
        bm = e["best_model"]
        rows.append({"Output": e["label"], "Unit": e["unit"], "Best model": bm,
                     "CV R²": e["loo_cv"][bm]["R2"], "CV RMSE": e["loo_cv"][bm]["RMSE"],
                     "Validation R²": (e.get("validation") or {}).get("R2"),
                     "Validation RMSE": (e.get("validation") or {}).get("RMSE")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    tsel = st.selectbox("Look at one output in detail", list(METRICS["summary"].keys()),
                        format_func=lambda t: METRICS["summary"][t]["label"])
    e = METRICS["summary"][tsel]
    left, right = st.columns(2)
    with left:
        comp = pd.DataFrame([{"Model": k, **v} for k, v in e["loo_cv"].items()]).sort_values("RMSE")
        st.markdown("**All five models compared (cross-validation)**")
        st.dataframe(comp, width="stretch", hide_index=True)
        imp = pd.DataFrame({"Input": list(e["importance"].keys()), "Importance": list(e["importance"].values())})
        fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Input", orientation="h", height=250)
        fig.update_layout(margin=dict(t=30), title="Which input matters most (permutation importance)")
        st.plotly_chart(fig, width="stretch")
    with right:
        sub = LOO[LOO["target"] == tsel]
        fig = go.Figure()
        fig.add_scatter(x=sub["actual"], y=sub["predicted"], mode="markers", name="CV (training runs)",
                        marker=dict(color="#5B8DEF", size=8))
        vs = VAL[VAL["target"] == tsel] if len(VAL) else pd.DataFrame()
        if len(vs):
            fig.add_scatter(x=vs["actual"], y=vs["predicted"], mode="markers", name="Validation runs (blind)",
                            marker=dict(color="#D9822B", size=11, symbol="diamond"))
        allv = pd.concat([sub["actual"], sub["predicted"]] + ([vs["actual"], vs["predicted"]] if len(vs) else []))
        lo_, hi_ = float(allv.min()), float(allv.max())
        fig.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="perfect", line=dict(dash="dash", color="gray"))
        fig.update_layout(height=430, xaxis_title=f"Measured ({e['unit']})", yaxis_title=f"Predicted ({e['unit']})",
                          title="Predicted vs measured", margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
    if len(vs):
        st.markdown("**Validation runs (blind test)**")
        st.dataframe(vs.drop(columns=["target"]).round(3), width="stretch", hide_index=True)
    st.markdown("**Temperature-curve models** (cross-validated by run)")
    st.dataframe(pd.DataFrame([{"Output": e["label"], "Best model": e["best_model"],
                                "CV R²": e["cv_groupkfold"][e["best_model"]]["R2"],
                                "CV RMSE (°C)": e["cv_groupkfold"][e["best_model"]]["RMSE"],
                                "Validation R²": (e.get("validation") or {}).get("R2")}
                               for e in METRICS["curve"].values()]), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Data explorer
# ---------------------------------------------------------------------------
with tab_data:
    st.subheader("Experimental runs")
    if not len(RUNS):
        st.info("No processed data found.")
    else:
        y_opt = [t for t in METRICS["summary"]]
        a, b = st.columns(2)
        ysel = a.selectbox("Output", y_opt, format_func=lambda t: METRICS["summary"][t]["label"], key="ex_y")
        xsel = b.selectbox("Plot against", ["Flow_lpm", "Conc_pct_ww", "C_rate"], key="ex_x")
        fig = px.scatter(RUNS, x=xsel, y=ysel, color="Fluid", symbol="Purpose", facet_col="C_rate" if xsel != "C_rate" else None,
                         color_discrete_map=FLUID_COLORS, hover_data=["Run_ID", "Conc_pct_ww", "Flow_lpm"], height=420)
        fig.update_layout(margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(RUNS, width="stretch", hide_index=True)
        st.download_button("Download run summary (CSV)", RUNS.to_csv(index=False), "btms_run_summary.csv", "text/csv")

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Project:** Comparative study of CuO and fused silica (SiO₂) nanofluids for liquid cooling in a
serpentine-channel Battery Thermal Management System (BTMS) for EVs.

**Team:** Bhavesh Chetwani, Chirag Gupta · **Guide:** Dr. Rajesh Kumar ·
Department of Mechanical Engineering, Dayalbagh Educational Institute, Agra.

**Experiments:** {C.BASE_FLUID}, CuO and SiO₂ coolants · concentrations {", ".join(f"{c:g}" for c in C.CONCENTRATIONS_PCT_WW)}% w/w ·
flow {", ".join(f"{q:g}" for q in C.FLOW_RATES_LPM)} L/min · C-rates {", ".join(f"{c:g}" for c in C.C_RATES)} ·
15 thermocouples + inlet/outlet pressure.

**How predictions work:** each measured run is reduced to its key outputs (peak temperature rise, ΔT,
coolant temperature rise, heat-transfer rate, h, Nu, pressure drop, pumping power). Five model types —
response-surface (2nd-order polynomial), Gaussian Process, Random Forest, Gradient Boosting and a small
neural network — are compared with leave-one-run-out cross-validation, and the most accurate one is kept for each output.

**Limits — please read:**
- The models only know the tested range. Outside it (other C-rates, flow rates, nanoparticles or channel
  designs) predictions are guesses.
- Results apply to this specific test setup (cell type, module layout, channel geometry).
- Temperature rise is predicted above ambient; the absolute temperature assumes the coolant starts near room temperature.
""")
