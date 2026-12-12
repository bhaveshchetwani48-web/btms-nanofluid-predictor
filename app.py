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
import plotly.io as pio
from plotly.subplots import make_subplots
import streamlit as st

import config as C
from exergy import EXERGY_OUTPUTS, exergy_from_predictions

st.set_page_config(page_title="BTMS Nanofluid Predictor", page_icon="🔋", layout="wide")

FLUID_COLORS = {"Water": "#2F78C4", "CuO": "#B5652A", "Al2O3": "#5E9E6E"}
INK, MUTED, GRID, COOL, HEAT = "#15232D", "#5A6B75", "#DFE5E9", "#0E7C86", "#D9472B"
T_LIMIT = 50.0   # upper battery temperature limit used on the site, °C
FLUID_NAMES = {"Water": "Water (base fluid)", "CuO": "CuO nanofluid", "Al2O3": "Alumina (Al₂O₃) nanofluid"}
INPUTS = ["Fluid", "Conc_pct_ww", "Flow_lpm", "C_rate"]
SHORT = {"Tmax_rise_C": "Max temp rise", "Tcell_avg_rise_C": "Avg cell temp rise", "dT_cell_max_C": "Module ΔT", "dT_coolant_C": "Coolant temp rise",
         "Q_W": "Heat-transfer rate", "h_W_m2K": "Heat-transfer coeff. h", "Nu": "Nusselt number",
         "Ex_gain_W": "Exergy gained by coolant", "Ex_dest_W": "Exergy destruction",
         "eta_II_pct": "Exergy efficiency"}
EXERGY_SOURCE = "Calculated from predicted Q, ΔT and cell temperature"
# columns of run_summary.csv that must not appear on the site (pressure drop / pumping power)
HIDDEN_RUN_COLS = ["dP_kPa", "Pump_W", "f_darcy"]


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
EXD = load_csv(os.path.join(C.MODELS_DIR, "exergy_derived.csv"))
RANGES = METRICS["input_ranges"]
VISIBLE = {t: e for t, e in METRICS["summary"].items() if not e.get("hidden")}   # never show hidden targets
EX_METRICS = METRICS.get("exergy_derived", {}).get("outputs", {})
INLET_OFFSET = METRICS.get("exergy_derived", {}).get("inlet_offset_C", 0.0)   # measured mean T_in − ambient
EX_READY = all(t in SUMMARY_MODELS for t in ["dT_coolant_C", "Tcell_avg_rise_C", "dP_kPa"])


def rmse(target):
    if target in EXERGY_OUTPUTS:
        return (EX_METRICS.get(target, {}).get("loo_cv") or {}).get("RMSE", float("nan"))
    e = METRICS["summary"][target]
    return e["loo_cv"][e["best_model"]]["RMSE"]


def exergy_from(p, fluid, conc, flow, amb):
    """Exergy for one setting from predicted outputs (same function train.py validates)."""
    if not EX_READY:
        return {}
    return exergy_from_predictions(fluid, conc, flow, amb, p["dT_coolant_C"], p["Tcell_avg_rise_C"],
                                   p["dP_kPa"], INLET_OFFSET)


def predict(fluid, conc, flow, c_rate, amb):
    X = pd.DataFrame([[fluid, conc, flow, c_rate]], columns=INPUTS)
    p = {t: float(m.predict(X)[0]) for t, m in SUMMARY_MODELS.items()}
    return {**p, **exergy_from(p, fluid, conc, flow, amb)}


def predict_many(df, amb):
    out = df.copy()
    for t, m in SUMMARY_MODELS.items():
        out[t] = m.predict(df[INPUTS])
    if EX_READY:
        ex = pd.DataFrame([exergy_from(r, r["Fluid"], r["Conc_pct_ww"], r["Flow_lpm"], amb)
                           for _, r in out.iterrows()], index=out.index)
        out = pd.concat([out, ex], axis=1)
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


# ---------------------------------------------------------------------------
# Look and feel
# ---------------------------------------------------------------------------
pio.templates["btms"] = go.layout.Template(layout=dict(
    font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=13),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=list(FLUID_COLORS.values()),
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#B8C3CA", ticks="outside", tickcolor="#B8C3CA"),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#B8C3CA"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    hoverlabel=dict(font_family="IBM Plex Sans, sans-serif"),
    margin=dict(l=10, r=10, t=40, b=10),
))
pio.templates.default = "btms"

st.markdown("""
<style>
.block-container {padding-top: 3.6rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.stTabs [data-baseweb="tab-list"] {gap: 1.6rem; border-bottom: 1px solid #D5DDE2;}
.stTabs [data-baseweb="tab"] {padding: 0.6rem 0; font-weight: 500;}
[data-testid="stSidebar"] h2 {font-size: 1.05rem; margin-top: 0.4rem;}

.app-head {margin-bottom: 1.2rem;}
.app-head h1 {font-family: 'IBM Plex Sans Condensed', sans-serif; font-weight: 600; font-size: 2.1rem;
  line-height: 1.1; margin: 0; padding: 0;}
.app-head p {color: #5A6B75; margin: 0.35rem 0 0; font-size: 0.95rem;}

.condition {font-size: 1.05rem; color: #15232D; margin: 0.4rem 0 1rem;}
.condition span {color: #5A6B75;}

.gauge {background: #FFFFFF; border: 1px solid #D5DDE2; border-radius: 0.6rem; padding: 1.4rem 1.6rem 1.2rem;}
.gauge-label {font-size: 0.9rem; color: #5A6B75;}
.gauge-value {font-family: 'IBM Plex Sans Condensed', sans-serif; font-weight: 600; font-size: 4.2rem;
  line-height: 1; margin: 0.35rem 0 0.4rem; font-variant-numeric: tabular-nums;}
.gauge-value small {font-size: 1.6rem; font-weight: 500; color: #5A6B75; margin-left: 0.15rem;}
.gauge-note {font-size: 0.88rem; color: #5A6B75;}
.scale {position: relative; height: 0.7rem; border-radius: 999px; margin: 2.1rem 0 0.4rem;}
.scale-mark {position: absolute; top: -0.55rem; width: 3px; height: 1.8rem; background: #15232D;
  border-radius: 2px; transform: translateX(-50%);}
.scale-mark b {position: absolute; bottom: 2.05rem; left: 50%; transform: translateX(-50%); white-space: nowrap;
  font-size: 0.78rem; font-weight: 600;}
.scale-limit {position: absolute; top: -0.35rem; height: 1.4rem; border-left: 2px dashed #15232D; opacity: .55;}
.scale-ticks {position: relative; height: 1.1rem; font-size: 0.75rem; color: #5A6B75;
  font-variant-numeric: tabular-nums;}
.scale-ticks span {position: absolute; transform: translateX(-50%);}
.scale-ticks span.lim {color: #D9472B; font-weight: 500;}

.panel {background: #FFFFFF; border: 1px solid #D5DDE2; border-radius: 0.6rem; padding: 1.1rem 1.3rem; height: 100%;}
.panel h4 {font-family: 'IBM Plex Sans Condensed', sans-serif; font-weight: 600; font-size: 1.05rem; margin: 0 0 0.6rem;
  padding: 0;}
.row {display: grid; grid-template-columns: 1fr auto auto; gap: 0.8rem; align-items: baseline;
  padding: 0.5rem 0; border-top: 1px solid #EDF1F3; font-size: 0.92rem;}
.row:first-of-type {border-top: none;}
.row .v {font-weight: 600; font-variant-numeric: tabular-nums; text-align: right;}
.row .d {font-size: 0.82rem; font-variant-numeric: tabular-nums; text-align: right; min-width: 6.5rem;}
.better {color: #0E7C86;} .worse {color: #D9472B;} .flat {color: #5A6B75;}
.verdict {margin-top: 0.7rem; font-size: 0.88rem; color: #5A6B75;}
.verdict b {color: #15232D;}

table.outputs {width: 100%; border-collapse: collapse; font-size: 0.92rem; background: #FFFFFF;
  border: 1px solid #D5DDE2; border-radius: 0.6rem; overflow: hidden;}
table.outputs th, table.outputs td {border: none;}
table.outputs th {text-align: left; font-weight: 500; color: #5A6B75; background: #E8EDF0; padding: 0.55rem 0.9rem;}
table.outputs td {padding: 0.55rem 0.9rem; border-top: 1px solid #EDF1F3;}
table.outputs td.num {text-align: right; font-variant-numeric: tabular-nums;}
table.outputs th.num {text-align: right;}
table.outputs td.val {font-weight: 600;}

.section-title {font-family: 'IBM Plex Sans Condensed', sans-serif; font-weight: 600; font-size: 1.25rem;
  margin: 2rem 0 0.2rem;}
.section-note {color: #5A6B75; font-size: 0.9rem; margin-bottom: 0.6rem; max-width: 75ch;}
</style>
""", unsafe_allow_html=True)


def html(s):
    """Render a block of our own HTML (lines are left-stripped so Markdown never treats them as code)."""
    st.markdown("\n".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def section(title, note=None):
    html(f'<div class="section-title">{title}</div>' + (f'<div class="section-note">{note}</div>' if note else ""))


def fluid_label(f, c):
    return f"{f} {c:g}%" if c else f


def other_conc(f):
    """Concentration to use for a coolant the user did not pick (middle of its tested range)."""
    if f == C.BASE_FLUID:
        return 0.0
    if fluid != C.BASE_FLUID:
        return conc
    return float(np.mean(RANGES["Conc_pct_ww"].get(f, [min(C.CONCENTRATIONS_PCT_WW), max(C.CONCENTRATIONS_PCT_WW)])))


FMT = {"Tmax_rise_C": "{:.1f}", "Tcell_avg_rise_C": "{:.1f}", "dT_cell_max_C": "{:.2f}", "dT_coolant_C": "{:.2f}", "Q_W": "{:.1f}",
       "h_W_m2K": "{:.0f}", "Nu": "{:.2f}", "Ex_gain_W": "{:.3f}", "Ex_dest_W": "{:.2f}", "eta_II_pct": "{:.1f}"}


def fmt(t, v):
    """Format a value with the output's number format; '–' when it could not be calculated."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return FMT.get(t, "{:.3g}").format(v) if np.isfinite(v) else "–"


def label_of(t):
    return EXERGY_OUTPUTS[t][0] if t in EXERGY_OUTPUTS else METRICS["summary"][t]["label"]


def unit_of(t):
    u = EXERGY_OUTPUTS[t][1] if t in EXERGY_OUTPUTS else METRICS["summary"][t]["unit"]
    return "" if u == "–" else u


# ---------------------------------------------------------------------------
# Sidebar: operating condition
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Operating condition")
    fluid = st.selectbox("Coolant", C.FLUIDS, format_func=lambda f: FLUID_NAMES.get(f, f))
    if fluid == C.BASE_FLUID:
        conc = 0.0
    else:
        lo, hi = RANGES["Conc_pct_ww"].get(fluid, [min(C.CONCENTRATIONS_PCT_WW), max(C.CONCENTRATIONS_PCT_WW)])
        conc = st.slider("Nanoparticle concentration (% w/w)", float(lo), float(hi), float(round((lo + hi) / 2, 1)), 0.1)
    flo, fhi = RANGES["Flow_lpm"]
    flow = st.slider("Coolant flow rate (L/min)", round(flo, 1), round(fhi, 1), 2.0, 0.1)
    clo, chi = RANGES["C_rate"]
    c_rate = st.slider("Battery discharge C-rate", float(clo), float(chi), 1.0, 0.05)
    ambient = st.number_input("Ambient temperature (°C)", 15.0, 45.0, 30.0, 0.5)

warn = range_warnings(fluid, conc, flow, c_rate)
pred = predict(fluid, conc, flow, c_rate, ambient)
base = predict(C.BASE_FLUID, 0.0, flow, c_rate, ambient)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
html("""
<div class="app-head">
<h1>BTMS Nanofluid Predictor</h1>
<p>Predicts how a serpentine-channel liquid cooling plate keeps a Li-ion battery module cool with water,
CuO or alumina (Al₂O₃) nanofluid. Set the operating condition in the sidebar.</p>
</div>
""")

tab_pred, tab_curve, tab_opt, tab_perf, tab_data, tab_about = st.tabs(
    ["Predict", "Temperature curve", "Best setting by exergy", "Model accuracy", "Experimental data", "About"])

# ---------------------------------------------------------------------------
# Predict
# ---------------------------------------------------------------------------
with tab_pred:
    if warn:
        st.error("Outside the tested range: " + "; ".join(warn) + ". Predictions here are not reliable.")

    html(f'<div class="condition">{FLUID_NAMES.get(fluid, fluid)}'
         + (f", {conc:g}% w/w" if conc else "")
         + f' <span>at</span> {flow:g} L/min <span>and</span> {c_rate:g}C discharge</div>')

    tmax_abs = ambient + pred["Tmax_rise_C"]
    lo_t = min(20.0, ambient - 2)
    hi_t = max(T_LIMIT + 5, tmax_abs + 3)   # keep the limit mark off the edge
    pos = lambda v: max(0.0, min(100.0, (v - lo_t) / (hi_t - lo_t) * 100))
    stops = ", ".join(f"{col} {pos(t):.1f}%" for t, col in
                      [(lo_t, "#2F78C4"), (35, "#58B3B0"), (40, "#E9C46A"), (T_LIMIT, "#E07A3F"), (hi_t, HEAT)])
    ticks = "".join(f'<span style="left:{pos(t):.1f}%">{t:g}</span>'
                    for t in range(int(np.ceil(lo_t / 10) * 10), int(hi_t) + 1, 10) if abs(t - T_LIMIT) > 3)
    ticks += f'<span class="lim" style="left:{pos(T_LIMIT):.1f}%">{T_LIMIT:g} °C limit</span>'
    margin_c = T_LIMIT - tmax_abs
    note = (f"{margin_c:.1f} °C below the {T_LIMIT:g} °C limit" if margin_c >= 0
            else f"{-margin_c:.1f} °C above the {T_LIMIT:g} °C limit")

    left, right = st.columns([1.25, 1], gap="medium")
    with left:
        html(f"""
<div class="gauge">
<div class="gauge-label">Predicted peak battery temperature</div>
<div class="gauge-value">{tmax_abs:.1f}<small>°C</small></div>
<div class="gauge-note">{pred['Tmax_rise_C']:.1f} °C above the {ambient:g} °C room, {note}.
Typical model error ±{rmse('Tmax_rise_C'):.1f} °C.</div>
<div class="scale" style="background: linear-gradient(90deg, {stops});">
<div class="scale-limit" style="left:{pos(T_LIMIT):.1f}%"></div>
<div class="scale-mark" style="left:{pos(tmax_abs):.1f}%"><b>{tmax_abs:.1f} °C</b></div>
</div>
<div class="scale-ticks">{ticks}</div>
</div>
""")

    with right:
        if fluid == C.BASE_FLUID:
            rows = ""
            for t in ["dT_cell_max_C", "dT_coolant_C", "Ex_dest_W", "eta_II_pct"]:
                if t in pred:
                    rows += (f'<div class="row"><span>{SHORT[t]}</span><span class="v">{fmt(t, pred[t])} '
                             f'{unit_of(t)}</span><span class="d flat">±{fmt(t, rmse(t))}</span></div>')
            html(f'<div class="panel"><h4>Key readings</h4>{rows}'
                 '<div class="verdict">Pick CuO or Al₂O₃ in the sidebar to compare a nanofluid against water.</div></div>')
        else:
            def delta_row(label, t, lower_is_better, pct, diff_unit=None):
                v, b = pred[t], base[t]
                diff = (v / b - 1) * 100 if pct and b else v - b
                if not np.isfinite(diff):
                    cls, d = "flat", "–"
                else:
                    better = (diff < 0) == lower_is_better
                    cls = "flat" if abs(diff) < (0.5 if pct else 0.05) else ("better" if better else "worse")
                    d = f"{diff:+.1f}%" if pct else f"{diff:+.2f} {diff_unit or unit_of(t)}"
                return (f'<div class="row"><span>{label}</span><span class="v">{fmt(t, v)} {unit_of(t)}</span>'
                        f'<span class="d {cls}">{d} vs water</span></div>')
            rows = delta_row("Max temperature rise", "Tmax_rise_C", True, False)
            rows += delta_row("Module ΔT", "dT_cell_max_C", True, False) if "dT_cell_max_C" in pred else ""
            rows += delta_row("Nusselt number", "Nu", False, True) if "Nu" in pred else ""
            rows += delta_row("Exergy destruction", "Ex_dest_W", True, True) if "Ex_dest_W" in pred else ""
            # efficiency is already a percentage, so compare it in percentage points
            rows += delta_row("Exergy efficiency", "eta_II_pct", False, False, "pts") if "eta_II_pct" in pred else ""
            html(f'<div class="panel"><h4>Against plain water</h4>{rows}</div>')

    section("Every predicted output",
            "Typical error is the cross-validated RMSE: how far off the model usually is on a run it has not seen.")
    body = ""
    out_rows = [(t, e["best_model"]) for t, e in VISIBLE.items()]
    out_rows += [(t, EXERGY_SOURCE) for t in EXERGY_OUTPUTS if t in pred]
    for t, used in out_rows:
        err = fmt(t, rmse(t))
        body += (f"<tr><td>{label_of(t)}</td><td class='num val'>{fmt(t, pred[t])} {unit_of(t)}</td>"
                 f"<td class='num'>{'±' + err if err != '–' else err}</td><td>{used}</td></tr>")
    html(f"<table class='outputs'><tr><th>Output</th><th class='num'>Prediction</th><th class='num'>Typical error</th>"
         f"<th>Model used</th></tr>{body}</table>")

    section("All three coolants at this flow rate and C-rate",
            "Nanofluids use the concentration chosen in the sidebar, or the middle of their tested range when water is selected.")
    comp = pd.DataFrame([{"Coolant": f, "Conc": other_conc(f), **predict(f, other_conc(f), flow, c_rate, ambient)} for f in C.FLUIDS])
    show = [t for t in ["Tmax_rise_C", "dT_cell_max_C", "Nu", "eta_II_pct"] if t in comp]
    fig = make_subplots(rows=1, cols=len(show), horizontal_spacing=0.07,
                        subplot_titles=[f"{SHORT[t]}" + (f" ({unit_of(t)})" if unit_of(t) else "") for t in show])
    names = [fluid_label(f, c) for f, c in zip(comp["Coolant"], comp["Conc"])]
    for i, t in enumerate(show, start=1):
        fig.add_bar(x=names, y=comp[t], marker_color=[FLUID_COLORS.get(f) for f in comp["Coolant"]],
                    showlegend=False, row=1, col=i, width=0.6,
                    text=[fmt(t, v) for v in comp[t]], textposition="outside", cliponaxis=False)
    fig.update_annotations(font_size=13, font_color=MUTED)
    fig.update_yaxes(showticklabels=False, showgrid=False)
    fig.update_layout(height=330, margin=dict(t=50, b=10))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------------------
# Temperature curve
# ---------------------------------------------------------------------------
with tab_curve:
    section("Battery temperature during the discharge",
            f"Predicted from the start of discharge until the cells are empty ({C.discharge_minutes(c_rate):.0f} min at {c_rate:g}C).")
    if not CURVE_MODELS:
        st.info("No curve models are trained yet. Run train.py to create them.")
    else:
        a, b = st.columns([3, 1])
        curve_names = {"Tmax_rise_C": "Hottest cell", "Tavg_rise_C": "Average cell", "dT_cell_C": "Spread across module (ΔT)"}
        what = a.radio("Show", list(METRICS["curve"].keys()), horizontal=True,
                       format_func=lambda t: curve_names.get(t, METRICS["curve"][t]["label"]), label_visibility="collapsed")
        compare = b.toggle("Compare all coolants", value=True)
        fig = go.Figure()
        for f in (C.FLUIDS if compare else [fluid]):
            c_ = conc if f == fluid else other_conc(f)
            cv = predict_curve(f, c_, flow, c_rate)
            y = cv[what] + (ambient if "rise" in what else 0)
            fig.add_scatter(x=cv["Time_min"], y=y, mode="lines", name=fluid_label(f, c_),
                            line=dict(color=FLUID_COLORS.get(f), width=3.5 if f == fluid else 2))
        if len(TS):
            m = TS[(TS["Fluid"] == fluid) & (np.isclose(TS["Conc_pct_ww"], conc)) &
                   (np.abs(TS["Flow_lpm"] - flow) < 0.15) & (np.isclose(TS["C_rate"], c_rate))]
            for rid, g in m.groupby("Run_ID"):
                y = g[what] + (ambient if "rise" in what else 0)
                fig.add_scatter(x=g["Time_min"], y=y, mode="markers", name=f"Measured run {rid}",
                                marker=dict(color=FLUID_COLORS.get(fluid), size=8, symbol="circle-open", line_width=2))
        if "rise" in what:
            fig.add_hline(y=T_LIMIT, line_dash="dash", line_color=HEAT, line_width=1.5,
                          annotation_text=f"{T_LIMIT:g} °C limit", annotation_font_color=HEAT,
                          annotation_position="top left")
        fig.update_layout(height=460, xaxis_title="Minutes since discharge started",
                          yaxis_title="Temperature (°C)" if "rise" in what else "°C")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        e = METRICS["curve"][what]
        st.caption(f"Model: {e['best_model']}. Typical error ±{e['cv_groupkfold'][e['best_model']]['RMSE']:.2f} °C, "
                   "cross-validated by run. Open circles show a measured run with exactly these settings, when one exists.")

# ---------------------------------------------------------------------------
# Best setting finder
# ---------------------------------------------------------------------------
with tab_opt:
    section("Best setting by exergy",
            "Searches every coolant, concentration and flow rate in the tested range, and picks the one that keeps "
            "the battery within your limits with the lowest exergy destruction, so the least useful energy is lost.")
    a, b, c = st.columns(3)
    oc = a.slider("Battery C-rate", float(clo), float(chi), float(c_rate), 0.05, key="opt_c")
    limit = b.number_input("Max battery temperature (°C)", 25.0, 60.0, T_LIMIT, 0.5)
    dlimit = c.number_input("Max temperature spread across module (°C)", 0.5, 15.0, 5.0, 0.5)
    grid = []
    for f in C.FLUIDS:
        concs = [0.0] if f == C.BASE_FLUID else list(np.arange(RANGES["Conc_pct_ww"][f][0],
                                                               RANGES["Conc_pct_ww"][f][1] + 1e-9, 0.1))
        for cc in concs:
            for q in np.arange(flo, fhi + 1e-9, 0.1):
                grid.append({"Fluid": f, "Conc_pct_ww": round(cc, 2), "Flow_lpm": round(q, 2), "C_rate": oc})
    G = predict_many(pd.DataFrame(grid), ambient)
    G["Tmax_C"] = ambient + G["Tmax_rise_C"]
    ok = G["Tmax_C"] <= limit
    if "dT_cell_max_C" in G:
        ok &= G["dT_cell_max_C"] <= dlimit
    G["Meets limits"] = np.where(ok, "Meets limits", "Too hot")
    feas = G[ok].sort_values("Ex_dest_W" if "Ex_dest_W" in G else "Flow_lpm")
    if len(feas):
        best = feas.iloc[0]
        html(f"""
<div class="panel" style="margin: 0.6rem 0 0.4rem;">
<h4>Best setting</h4>
<div class="row"><span>Coolant</span><span class="v">{FLUID_NAMES.get(best['Fluid'], best['Fluid'])}
{f"at {best['Conc_pct_ww']:g}% w/w" if best['Conc_pct_ww'] else ""}</span><span></span></div>
<div class="row"><span>Flow rate</span><span class="v">{best['Flow_lpm']:g} L/min</span><span></span></div>
<div class="row"><span>Peak battery temperature</span><span class="v">{best['Tmax_C']:.1f} °C</span><span></span></div>
<div class="row"><span>Module ΔT</span><span class="v">{best['dT_cell_max_C']:.2f} °C</span><span></span></div>
{f'<div class="row"><span>Exergy destruction</span><span class="v">{fmt("Ex_dest_W", best["Ex_dest_W"])} W</span><span></span></div>' if "Ex_dest_W" in best else ""}
{f'<div class="row"><span>Exergy efficiency</span><span class="v">{fmt("eta_II_pct", best["eta_II_pct"])} %</span><span></span></div>' if "eta_II_pct" in best else ""}
</div>
""")
    else:
        st.error("No setting in the tested range meets these limits. Raise the limits or lower the C-rate.")
    if "Ex_dest_W" in G:
        fig = go.Figure()
        hover = "%{customdata[0]}<br>%{customdata[1]:g}% w/w, %{customdata[2]:g} L/min<br>%{y:.1f} °C, %{x:.2f} W<extra></extra>"
        bad = G[~ok]
        fig.add_scatter(x=bad["Ex_dest_W"], y=bad["Tmax_C"], mode="markers", name="Breaks a limit",
                        marker=dict(color="#B8C3CA", size=6, symbol="x-thin-open", line_width=1.5),
                        customdata=bad[["Fluid", "Conc_pct_ww", "Flow_lpm"]], hovertemplate=hover)
        for f in C.FLUIDS:
            g = G[ok & (G["Fluid"] == f)]
            fig.add_scatter(x=g["Ex_dest_W"], y=g["Tmax_C"], mode="markers", name=FLUID_NAMES.get(f, f),
                            marker=dict(color=FLUID_COLORS[f], size=7, opacity=0.85),
                            customdata=g[["Fluid", "Conc_pct_ww", "Flow_lpm"]], hovertemplate=hover)
        fig.update_xaxes(title="Exergy destruction (W)")
        fig.update_yaxes(title="Peak battery temperature (°C)")
        fig.add_hline(y=limit, line_dash="dash", line_color=HEAT, line_width=1.5,
                      annotation_text="Your limit", annotation_font_color=HEAT, annotation_position="top left")
        fig.update_layout(height=430)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption("Lower left is best: a cool battery with little exergy destroyed.")
    cols_show = [c_ for c_ in ["Fluid", "Conc_pct_ww", "Flow_lpm", "Tmax_C", "dT_cell_max_C", "Ex_dest_W", "eta_II_pct", "Nu"]
                 if c_ in feas]
    section("Ten best settings that meet your limits")
    st.dataframe(feas[cols_show].head(10).round(3), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Model accuracy
# ---------------------------------------------------------------------------
with tab_perf:
    section("How accurate the models are",
            "Each output has its own model. Five model types were compared with leave-one-run-out cross-validation: "
            "train on every run but one, predict the one left out, and repeat for every run. The most accurate type "
            "was kept. Validation runs were never used in training, so they are a blind test at in-between settings.")
    rows = []
    for t, e in VISIBLE.items():
        bm = e["best_model"]
        rows.append({"Output": e["label"], "Unit": e["unit"], "Best model": bm,
                     "CV R²": e["loo_cv"][bm]["R2"], "CV RMSE": e["loo_cv"][bm]["RMSE"],
                     "Validation R²": (e.get("validation") or {}).get("R2"),
                     "Validation RMSE": (e.get("validation") or {}).get("RMSE")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    tsel = st.selectbox("Look at one output in detail", list(VISIBLE),
                        format_func=lambda t: METRICS["summary"][t]["label"])
    e = METRICS["summary"][tsel]
    left, right = st.columns(2, gap="large")
    with left:
        comp = pd.DataFrame([{"Model": k, **v} for k, v in e["loo_cv"].items()]).sort_values("RMSE")
        section("All five models, cross-validated")
        st.dataframe(comp, width="stretch", hide_index=True)
        imp = pd.DataFrame({"Input": list(e["importance"].keys()), "Importance": list(e["importance"].values())})
        section("Which input matters most", "Permutation importance: how much the error grows when one input is shuffled.")
        fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Input", orientation="h", height=240,
                     color_discrete_sequence=[COOL])
        fig.update_layout(margin=dict(t=10), xaxis_title="", yaxis_title="")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    with right:
        section("Predicted against measured")
        sub = LOO[LOO["target"] == tsel]
        fig = go.Figure()
        vs = VAL[VAL["target"] == tsel] if len(VAL) else pd.DataFrame()
        allv = pd.concat([sub["actual"], sub["predicted"]] + ([vs["actual"], vs["predicted"]] if len(vs) else []))
        lo_, hi_ = float(allv.min()), float(allv.max())
        fig.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", name="Perfect prediction",
                        line=dict(dash="dash", color="#9AA7B0", width=1.5))
        fig.add_scatter(x=sub["actual"], y=sub["predicted"], mode="markers", name="Training runs (cross-validated)",
                        marker=dict(color=COOL, size=8, opacity=0.8))
        if len(vs):
            fig.add_scatter(x=vs["actual"], y=vs["predicted"], mode="markers", name="Validation runs (blind)",
                            marker=dict(color=HEAT, size=11, symbol="diamond"))
        fig.update_layout(height=440, xaxis_title=f"Measured ({e['unit']})", yaxis_title=f"Predicted ({e['unit']})")
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    if len(vs):
        section("Validation runs (blind test)")
        st.dataframe(vs.drop(columns=["target"]).round(3), width="stretch", hide_index=True)
    section("Exergy (calculated from predictions)",
            "Exergy is not learned by its own model, because it amplifies thermocouple noise. It is calculated with "
            "the second-law formulas from the predicted coolant temperature rise (which gives the heat-transfer rate), "
            "average cell temperature and the friction losses in the channel. The coolant is taken to enter "
            f"{INLET_OFFSET:.2f} °C above room temperature, the average measured in the training runs. Here those "
            "cross-validated predictions are compared with the exergy measured in each run (runs with a coolant "
            "rise below 0.3 °C have no measured exergy).")
    if EX_METRICS and len(EXD):
        st.dataframe(pd.DataFrame([{"Output": e["label"], "Unit": e["unit"],
                                    "Runs compared": (e.get("loo_cv") or {}).get("n_runs"),
                                    "CV R²": (e.get("loo_cv") or {}).get("R2"),
                                    "CV RMSE": (e.get("loo_cv") or {}).get("RMSE"),
                                    "Validation R²": (e.get("validation") or {}).get("R2"),
                                    "Validation RMSE": (e.get("validation") or {}).get("RMSE")}
                                   for e in EX_METRICS.values()]), width="stretch", hide_index=True)
        ex_ts = list(EX_METRICS)
        fig = make_subplots(rows=1, cols=len(ex_ts), horizontal_spacing=0.08,
                            subplot_titles=[f"{SHORT[t]} ({unit_of(t)})" for t in ex_ts])
        for i, t in enumerate(ex_ts, start=1):
            d = EXD.dropna(subset=[f"{t}_measured", f"{t}_derived"])
            if not len(d):
                continue
            lo_, hi_ = float(d[[f"{t}_measured", f"{t}_derived"]].min().min()), float(d[[f"{t}_measured", f"{t}_derived"]].max().max())
            fig.add_scatter(x=[lo_, hi_], y=[lo_, hi_], mode="lines", line=dict(dash="dash", color="#9AA7B0", width=1.5),
                            name="Perfect prediction", showlegend=i == 1, row=1, col=i)
            for purpose, colr, sym, size in [("Train", COOL, "circle", 8), ("Validation", HEAT, "diamond", 11)]:
                g = d[d["Purpose"] == purpose]
                fig.add_scatter(x=g[f"{t}_measured"], y=g[f"{t}_derived"], mode="markers",
                                name="Training runs (cross-validated)" if purpose == "Train" else "Validation runs (blind)",
                                marker=dict(color=colr, size=size, symbol=sym, opacity=0.85), showlegend=i == 1,
                                customdata=g[["Run_ID"]], hovertemplate="%{customdata[0]}: measured %{x:.3g}, "
                                                                        "calculated %{y:.3g}<extra></extra>",
                                row=1, col=i)
            fig.update_xaxes(title_text="Measured", row=1, col=i)
        fig.update_yaxes(title_text="Calculated from predictions", row=1, col=1)
        fig.update_annotations(font_size=13, font_color=MUTED)
        fig.update_layout(height=380, margin=dict(t=70))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    else:
        st.info("No exergy comparison yet. Run train.py to create it.")
    section("Temperature-curve models", "Cross-validated by run, so no run is in training and testing at once.")
    st.dataframe(pd.DataFrame([{"Output": e["label"], "Best model": e["best_model"],
                                "CV R²": e["cv_groupkfold"][e["best_model"]]["R2"],
                                "CV RMSE (°C)": e["cv_groupkfold"][e["best_model"]]["RMSE"],
                                "Validation R²": (e.get("validation") or {}).get("R2")}
                               for e in METRICS["curve"].values()]), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Experimental data
# ---------------------------------------------------------------------------
with tab_data:
    section("Experimental runs", "Every finished run, reduced to its key outputs.")
    if not len(RUNS):
        st.info("No processed data yet. Run process_data.py on the filled Excel sheet.")
    else:
        a, b = st.columns(2)
        runs_shown = RUNS.drop(columns=[c_ for c_ in HIDDEN_RUN_COLS if c_ in RUNS])
        y_opts = list(VISIBLE) + [t for t in EXERGY_OUTPUTS if t in runs_shown]
        ysel = a.selectbox("Output", y_opts, key="ex_y",
                           format_func=lambda t: label_of(t) + (" (measured)" if t in EXERGY_OUTPUTS else ""))
        xsel = b.selectbox("Plot against", ["Flow_lpm", "Conc_pct_ww", "C_rate"], key="ex_x",
                           format_func={"Flow_lpm": "Flow rate (L/min)", "Conc_pct_ww": "Concentration (% w/w)",
                                        "C_rate": "C-rate"}.get)
        fig = px.scatter(runs_shown, x=xsel, y=ysel, color="Fluid", symbol="Purpose",
                         facet_col="C_rate" if xsel != "C_rate" else None,
                         color_discrete_map=FLUID_COLORS, hover_data=["Run_ID", "Conc_pct_ww", "Flow_lpm"], height=420)
        fig.update_traces(marker=dict(size=9, opacity=0.85))
        fig.for_each_annotation(lambda an: an.update(text=an.text.replace("C_rate=", "C-rate "), font_color=MUTED))
        fig.update_layout(margin=dict(t=60))
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.dataframe(runs_shown, width="stretch", hide_index=True)
        st.download_button("Download run summary (CSV)", runs_shown.to_csv(index=False), "btms_run_summary.csv", "text/csv")

# ---------------------------------------------------------------------------
# About
# ---------------------------------------------------------------------------
with tab_about:
    left, right = st.columns([1.4, 1], gap="large")
    with left:
        st.markdown(f"""
### About this project
Comparative study of CuO and alumina (Al₂O₃) nanofluids for liquid cooling in a serpentine-channel
battery thermal management system (BTMS) for electric vehicles.

**Team:** Bhavesh Chetwani and Chirag Gupta
**Guide:** Dr. Rajesh Kumar
**Department:** Mechanical Engineering, Dayalbagh Educational Institute, Agra

### How the predictions work
Each measured run is reduced to its key outputs: peak and average cell temperature rise, temperature spread,
coolant temperature rise, heat-transfer rate, h and Nu. Five model types (second-order response
surface, Gaussian process, random forest, gradient boosting and a small neural network) are compared with
leave-one-run-out cross-validation, and the most accurate one is kept for each output.

Exergy gained by the coolant, exergy destruction and second-law (exergy) efficiency are not learned directly.
They are calculated with the second-law formulas from the predicted outputs, taking room temperature as the
dead state and the coolant inlet as {INLET_OFFSET:.2f} °C above room temperature (the average measured in the runs).
""")
    with right:
        st.markdown(f"""
### Tested range
- Coolants: {C.BASE_FLUID}, CuO and Al₂O₃
- Concentrations: {", ".join(f"{c:g}" for c in C.CONCENTRATIONS_PCT_WW)}% w/w
- Flow rates: {", ".join(f"{q:g}" for q in C.FLOW_RATES_LPM)} L/min
- C-rates: {", ".join(f"{c:g}" for c in C.C_RATES)}
- Sensors: 15 thermocouples, inlet and outlet pressure

### Limits
- The models only know the tested range. Outside it, predictions are guesses.
- Results apply to this test setup: its cells, module layout and channel geometry.
- Temperature rise is predicted above room temperature, assuming the coolant starts near room temperature.
- The battery temperature limit used on this site is {T_LIMIT:g} °C.
""")
