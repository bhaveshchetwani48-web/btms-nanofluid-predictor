"""
process_data.py — turns the filled Excel sheet into clean ML datasets.

    python process_data.py data/BTMS_experiment_data.xlsx

Outputs (in processed/):
  run_summary.csv   one row per run  : inputs + Tmax, ΔT, coolant rise, Q, h, Nu, exergy, ΔP, pumping power ...
  timeseries.csv    one row per reading: inputs + time + cell temperatures (for temperature-curve model)
  qc_report.txt     problems found in the data (read this every time!)

Formulas used (quasi-steady window = last STEADY_WINDOW_FRACTION of each run):
  V̇   = flow[lpm] / 60000                       (m3/s)
  ṁ    = ρ_nf · V̇                               (kg/s)
  Q    = ṁ · cp_nf · (T_out − T_in)              (W)      heat absorbed by coolant
  h    = Q / (A · (T_cell,avg − T_bulk))         (W/m2K)  apparent / overall coefficient
  Nu   = h · D_h / k_nf
  Re   = ρ_nf · u · D_h / μ_nf ,   u = V̇ / A_cross
  ΔP   = P_in − P_out                            (kPa)
  W_p  = V̇ · ΔP                                  (W)      pumping power
  f    = 2 · ΔP · D_h / (ρ_nf · u² · L)          Darcy friction factor
  (ΔP and W_p are recorded in run_summary.csv for reference and for the exergy balance below,
   but they are not model outputs.)

Exergy (second-law) analysis, same quasi-steady window, all temperatures in kelvin:
  T0   = run's ambient temperature (dead state)
  T_s  = mean cell-surface temperature
  T_m  = (T_in + T_out) / 2                     mean coolant temperature
  Ex_Q    = Q · (1 − T0/T_s)                              (W)  exergy of heat leaving the cells
  Ex_gain = ṁ · cp_nf · ((T_out − T_in) − T0·ln(T_out/T_in))  (W)  exergy gained by the coolant
  S_gen   = ṁ · cp_nf · ln(T_out/T_in) − Q/T_s + V̇·ΔP/T_m      (W/K) entropy generation, ΔP in Pa
  Ex_dest = T0 · S_gen                                     (W)  exergy destruction
  η_II    = Ex_gain / Ex_Q · 100                           (%)  second-law (exergy) efficiency
  The three exergy outputs are left blank (NaN) for a run when the coolant temperature rise is
  below 0.3 °C (thermocouple noise dominates), when Ex_Q ≤ 0 (cells not above ambient), or when
  pressure readings are missing. Each case is listed in qc_report.txt.
"""
import os
import sys

import numpy as np
import pandas as pd

import config as C
from properties import fluid_props

INPUT_COLS = ["Fluid", "Conc_pct_ww", "Flow_lpm", "C_rate"]
TARGETS = {
    # column               : (label for website, unit)
    "Tmax_rise_C":        ("Max battery temperature rise above ambient", "°C"),
    "dT_cell_max_C":      ("Max temperature difference across module (ΔT)", "°C"),
    "dT_coolant_C":       ("Coolant temperature rise (T_out − T_in)", "°C"),
    "Q_W":                ("Heat-transfer rate to coolant", "W"),
    "h_W_m2K":            ("Convective heat-transfer coefficient", "W/m²K"),
    "Nu":                 ("Nusselt number", "–"),
    "Ex_gain_W":          ("Exergy gained by coolant", "W"),
    "Ex_dest_W":          ("Exergy destruction", "W"),
    "eta_II_pct":         ("Exergy (second-law) efficiency", "%"),
}
MIN_COOLANT_RISE_C = 0.3   # below this, T_out − T_in is within thermocouple noise
KELVIN = 273.15


def load_excel(path):
    sheets = pd.read_excel(path, sheet_name=None)
    for name in ["Run_Log", "Readings"]:
        if name not in sheets:
            sys.exit(f"Sheet '{name}' not found in {path}. Did you rename it?")
    props = sheets.get("Fluid_Properties")
    demo = False
    if "How_to_fill" in sheets:
        first = pd.read_excel(path, sheet_name="How_to_fill", header=None, nrows=1)
        demo = "DEMO FILE" in str(first.iloc[0, 0])
    return sheets["Run_Log"], sheets["Readings"], props, bool(demo)


def process(path):
    run_log, readings, measured_props, demo = load_excel(path)
    qc = []
    d_h, a_cross, area = C.channel_geometry()

    run_log["Status"] = run_log["Status"].astype(str).str.strip().str.lower()
    done = run_log[run_log["Status"] == "done"].copy()
    skipped = len(run_log) - len(done)
    qc.append(f"{len(done)} runs marked Done, {skipped} skipped (Planned/Discard).")

    tc_cols = [f"T{i}" for i in range(1, C.N_THERMOCOUPLES + 1)]
    for col in tc_cols + ["P_in_kPa", "P_out_kPa"]:
        readings[col] = pd.to_numeric(readings[col], errors="coerce")

    summary_rows, ts_rows = [], []
    for _, run in done.iterrows():
        rid = run["Run_ID"]
        r = readings[readings["Run_ID"] == rid].copy()
        r = r.dropna(subset=C.CELL_TCS, how="all").sort_values("Time_min")
        if len(r) < 3:
            qc.append(f"[SKIP] {rid}: fewer than 3 readings filled in.")
            continue

        missing = r[C.CELL_TCS].isna().sum().sum()
        if missing:
            qc.append(f"[WARN] {rid}: {missing} blank cell-thermocouple values (ignored in max/min).")

        fluid = run["Fluid"]
        conc = float(run["Conc_pct_ww"] or 0)
        flow = run.get("Flow_actual_lpm")
        flow = float(flow) if pd.notna(flow) else float(run["Flow_set_lpm"])
        props = fluid_props(fluid, conc, measured_props)

        cells = r[C.CELL_TCS]
        r["T_cell_max"] = cells.max(axis=1)
        r["T_cell_min"] = cells.min(axis=1)
        r["T_cell_avg"] = cells.mean(axis=1)
        r["dT_cell"] = r["T_cell_max"] - r["T_cell_min"]
        amb_series = r[C.AMBIENT_TC]
        ambient = amb_series.mean() if amb_series.notna().any() else float(run.get("Ambient_start_C") or np.nan)
        if np.isnan(ambient):
            qc.append(f"[SKIP] {rid}: no ambient temperature (fill {C.AMBIENT_TC} or Ambient_start_C).")
            continue

        # steady window
        t_end = r["Time_min"].max()
        win = r[r["Time_min"] >= t_end * (1 - C.STEADY_WINDOW_FRACTION)]
        t_in = win[C.COOLANT_IN_TC].mean()
        t_out = win[C.COOLANT_OUT_TC].mean()
        dT_cool = t_out - t_in
        t_bulk = (t_in + t_out) / 2
        wall_tcs = getattr(C, "PLATE_WALL_TCS", [])
        t_wall = win[wall_tcs].mean(axis=1).mean() if wall_tcs else win["T_cell_avg"].mean()

        v_dot = flow / 60000.0
        m_dot = props["rho"] * v_dot
        q = m_dot * props["cp"] * dT_cool
        denom = t_wall - t_bulk
        h = q / (area * denom) if denom > 0.1 else np.nan
        nu = h * d_h / props["k"] if pd.notna(h) else np.nan
        u = v_dot / a_cross
        re = props["rho"] * u * d_h / props["mu"]

        dp = (r["P_in_kPa"] - r["P_out_kPa"]).mean()
        pump = v_dot * dp * 1000 if pd.notna(dp) else np.nan
        f = 2 * dp * 1000 * d_h / (props["rho"] * u ** 2 * C.CHANNEL_LENGTH_M) if pd.notna(dp) else np.nan

        if dT_cool < 0.3:
            qc.append(f"[WARN] {rid}: coolant temperature rise only {dT_cool:.2f} °C — close to thermocouple "
                      f"accuracy, so Q/h/Nu for this run are unreliable.")
        if pd.isna(h):
            qc.append(f"[WARN] {rid}: could not compute h (cell temp not above coolant temp).")
        if pd.isna(dp):
            qc.append(f"[WARN] {rid}: no pressure readings.")

        # exergy (second-law) analysis over the steady window, temperatures in kelvin
        T0 = ambient + KELVIN
        T_s = win["T_cell_avg"].mean() + KELVIN
        T_i, T_o = t_in + KELVIN, t_out + KELVIN
        T_m = (T_i + T_o) / 2
        dp_win_pa = (win["P_in_kPa"] - win["P_out_kPa"]).mean() * 1000
        ex_q = q * (1 - T0 / T_s)
        ex_gain = ex_dest = eta_ii = np.nan
        ex_reasons = []
        if not dT_cool >= MIN_COOLANT_RISE_C:
            ex_reasons.append(f"coolant temperature rise {dT_cool:.2f} °C is below {MIN_COOLANT_RISE_C} °C")
        if not ex_q > 0:
            ex_reasons.append(f"Ex_Q = {ex_q:.3g} W is not positive (cells not above ambient)")
        if pd.isna(dp_win_pa):
            ex_reasons.append("pressure readings missing in the steady window")
        if ex_reasons:
            for why in ex_reasons:
                qc.append(f"[WARN] {rid}: exergy outputs left blank — {why}.")
        else:
            mcp = m_dot * props["cp"]
            ex_gain = mcp * ((T_o - T_i) - T0 * np.log(T_o / T_i))
            s_gen = mcp * np.log(T_o / T_i) - q / T_s + v_dot * dp_win_pa / T_m
            ex_dest = T0 * s_gen
            eta_ii = ex_gain / ex_q * 100

        tmax = r["T_cell_max"].max()
        summary_rows.append({
            "Run_ID": rid, "Purpose": run["Purpose"],
            "Fluid": fluid, "Conc_pct_ww": conc, "Flow_lpm": round(flow, 3), "C_rate": float(run["C_rate"]),
            "Ambient_C": round(ambient, 2), "Duration_min": t_end,
            "Tmax_C": round(tmax, 2),
            "Tmax_rise_C": round(tmax - ambient, 3),
            "dT_cell_max_C": round(r["dT_cell"].max(), 3),
            "dT_coolant_C": round(dT_cool, 3),
            "Q_W": round(q, 2),
            "h_W_m2K": round(h, 1) if pd.notna(h) else np.nan,
            "Nu": round(nu, 2) if pd.notna(nu) else np.nan,
            "Re": round(re, 0),
            "Ex_gain_W": round(ex_gain, 5) if pd.notna(ex_gain) else np.nan,
            "Ex_dest_W": round(ex_dest, 5) if pd.notna(ex_dest) else np.nan,
            "eta_II_pct": round(eta_ii, 3) if pd.notna(eta_ii) else np.nan,
            "dP_kPa": round(dp, 3) if pd.notna(dp) else np.nan,
            "Pump_W": round(pump, 4) if pd.notna(pump) else np.nan,
            "f_darcy": round(f, 5) if pd.notna(f) else np.nan,
            "phi_vol": round(props["phi"], 5), "k_nf": round(props["k"], 4), "mu_nf": props["mu"],
            "rho_nf": round(props["rho"], 1), "cp_nf": round(props["cp"], 1), "prop_source": props["source"],
        })

        for _, row in r.iterrows():
            ts_rows.append({
                "Run_ID": rid, "Purpose": run["Purpose"],
                "Fluid": fluid, "Conc_pct_ww": conc, "Flow_lpm": round(flow, 3), "C_rate": float(run["C_rate"]),
                "Time_min": row["Time_min"],
                "Ambient_C": round(ambient, 2),
                "Tmax_rise_C": round(row["T_cell_max"] - ambient, 3),
                "Tavg_rise_C": round(row["T_cell_avg"] - ambient, 3),
                "dT_cell_C": round(row["dT_cell"], 3),
            })

    summary = pd.DataFrame(summary_rows, columns=None if summary_rows else ["Run_ID", "Purpose"])
    ts = pd.DataFrame(ts_rows, columns=None if ts_rows else ["Run_ID", "Purpose"])
    os.makedirs(C.PROCESSED_DIR, exist_ok=True)
    summary.to_csv(os.path.join(C.PROCESSED_DIR, "run_summary.csv"), index=False)
    ts.to_csv(os.path.join(C.PROCESSED_DIR, "timeseries.csv"), index=False)
    with open(os.path.join(C.PROCESSED_DIR, "meta.txt"), "w") as fh:
        fh.write("DEMO" if demo else "REAL")
    qc.append(f"Processed {len(summary)} runs, {len(ts)} time-series rows. Data type: {'DEMO (synthetic)' if demo else 'REAL'}")
    with open(os.path.join(C.PROCESSED_DIR, "qc_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(qc))
    return summary, ts, qc


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/BTMS_experiment_data.xlsx"
    summary, ts, qc = process(path)
    warns = [q for q in qc if q.startswith("[")]
    for q in qc:
        if not q.startswith("["):
            print(q)
    if warns:
        print(f"{len(warns)} warnings/skips — first few:")
        for q in warns[:5]:
            print("  " + q)
        print("  Full list: processed/qc_report.txt")
