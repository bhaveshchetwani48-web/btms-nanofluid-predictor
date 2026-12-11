"""
exergy.py — the exergy (second-law) formulas, in ONE place.

Used by process_data.py (measured exergy of each run), train.py (exergy derived from
cross-validated predictions) and app.py (exergy for any setting, from the predictions).

All temperatures are converted to kelvin inside the function:
  T0   = dead state (room / ambient temperature)
  T_s  = mean cell-surface temperature
  T_out = T_in + ΔT_coolant,   T_m = (T_in + T_out) / 2
  V̇ = flow / 60000 (m3/s),  ṁ = ρ_nf · V̇,  ΔP in Pa

  Ex_Q    = Q · (1 − T0/T_s)                                   (W)   exergy of heat leaving the cells
  Ex_gain = ṁ · cp_nf · ((T_out − T_in) − T0 · ln(T_out/T_in))  (W)   exergy gained by the coolant
  S_gen   = ṁ · cp_nf · ln(T_out/T_in) − Q/T_s + V̇ · ΔP/T_m     (W/K) entropy generation
  Ex_dest = T0 · S_gen                                         (W)   exergy destruction
  η_II    = Ex_gain / Ex_Q · 100                               (%)   second-law (exergy) efficiency

exergy_from_predictions() is what train.py and app.py use: it applies the energy balance
Q = ṁ · cp · ΔT_coolant (as process_data.py does for measured Q). Using a separately predicted Q
would break S_gen, which is a small difference of two large terms (ṁcp·ln(T_out/T_in) and Q/T_s):
a few % disagreement between a Q model and a ΔT model is as large as S_gen itself.
The coolant inlet is taken as ambient + inlet_offset_C (mean measured T_in − ambient of the
training runs), because exergy gained depends on fractions of a degree between T_in and T0.

If Ex_Q ≤ 0 (cells not above the dead state), the coolant temperature rise is ≤ 0 (a predicted
rise can dip below zero at low heat loads, and a cooling-down coolant is not physical here),
or an input is missing, all three are NaN.
"""
import math

from properties import fluid_props

KELVIN = 273.15
NAN_RESULT = {"Ex_gain_W": math.nan, "Ex_dest_W": math.nan, "eta_II_pct": math.nan}

EXERGY_OUTPUTS = {
    # column       : (label for website, unit)
    "Ex_gain_W":  ("Exergy gained by coolant", "W"),
    "Ex_dest_W":  ("Exergy destruction", "W"),
    "eta_II_pct": ("Exergy (second-law) efficiency", "%"),
}


def _bad(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def exergy_of_heat(Q_W, T0_C, T_s_C):
    """Ex_Q = Q · (1 − T0/T_s): exergy of the heat leaving the cells (W)."""
    return Q_W * (1 - (T0_C + KELVIN) / (T_s_C + KELVIN))


def compute_exergy(fluid, conc, flow_lpm, T0_C, T_in_C, dT_coolant, T_s_C, Q_W, dP_kPa, measured=None):
    """Exergy gained, exergy destroyed and second-law efficiency for one operating point.

    measured: optional Fluid_Properties DataFrame, so ρ and cp match those used for Q.
    Returns a dict with Ex_gain_W, Ex_dest_W, eta_II_pct (NaN where it cannot be computed).
    """
    vals = [flow_lpm, T0_C, T_in_C, dT_coolant, T_s_C, Q_W, dP_kPa]
    if any(_bad(v) for v in vals):
        return dict(NAN_RESULT)
    flow_lpm, T0_C, T_in_C, dT_coolant, T_s_C, Q_W, dP_kPa = map(float, vals)

    props = fluid_props(fluid, conc, measured)
    T0, T_s = T0_C + KELVIN, T_s_C + KELVIN
    T_in = T_in_C + KELVIN
    T_out = T_in + dT_coolant
    T_m = (T_in + T_out) / 2

    ex_q = exergy_of_heat(Q_W, T0_C, T_s_C)
    if not ex_q > 0 or not dT_coolant > 0:
        return dict(NAN_RESULT)

    v_dot = flow_lpm / 60000.0
    mcp = props["rho"] * v_dot * props["cp"]
    ln_ratio = math.log(T_out / T_in)
    ex_gain = mcp * ((T_out - T_in) - T0 * ln_ratio)
    s_gen = mcp * ln_ratio - Q_W / T_s + v_dot * dP_kPa * 1000.0 / T_m
    return {"Ex_gain_W": ex_gain, "Ex_dest_W": T0 * s_gen, "eta_II_pct": ex_gain / ex_q * 100}


def exergy_from_predictions(fluid, conc, flow_lpm, ambient_C, dT_coolant, Tcell_avg_rise_C, dP_kPa,
                            inlet_offset_C=0.0):
    """Exergy for one setting from PREDICTED outputs (used by train.py and app.py).

    T0 = ambient, T_in = ambient + inlet_offset_C, T_s = ambient + average cell rise,
    Q = ṁ · cp · ΔT_coolant (energy balance, consistent with ΔT).
    """
    if any(_bad(v) for v in [flow_lpm, ambient_C, dT_coolant, Tcell_avg_rise_C, dP_kPa]):
        return dict(NAN_RESULT)
    props = fluid_props(fluid, conc)
    q = props["rho"] * float(flow_lpm) / 60000.0 * props["cp"] * float(dT_coolant)
    return compute_exergy(fluid, conc, flow_lpm, ambient_C, ambient_C + inlet_offset_C, dT_coolant,
                          ambient_C + Tcell_avg_rise_C, q, dP_kPa)
