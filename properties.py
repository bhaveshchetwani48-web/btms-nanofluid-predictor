"""
properties.py — thermophysical properties of the base fluid and nanofluids.

If you measured a property in the lab (Fluid_Properties sheet), the measured
value is used. Otherwise these standard correlations are used:
  volume fraction  : from weight fraction and densities
  density          : mixing rule
  specific heat    : Xuan & Roetzel (thermal-equilibrium) model
  thermal cond.    : Maxwell model
  viscosity        : Brinkman model
Correlations usually UNDER-predict real nanofluid viscosity, so measuring
viscosity is strongly recommended.
"""
import math

import config as C


def volume_fraction(conc_pct_ww, fluid):
    if fluid == C.BASE_FLUID or not conc_pct_ww:
        return 0.0
    w = conc_pct_ww / 100.0
    rp = C.PARTICLE_PROPS[fluid]["rho"]
    rb = C.BASE_FLUID_PROPS["rho"]
    return (w / rp) / (w / rp + (1 - w) / rb)


def correlation_props(fluid, conc_pct_ww):
    bf = C.BASE_FLUID_PROPS
    phi = volume_fraction(conc_pct_ww, fluid)
    if phi == 0.0:
        return {**bf, "phi": 0.0}
    p = C.PARTICLE_PROPS[fluid]
    rho = phi * p["rho"] + (1 - phi) * bf["rho"]
    cp = (phi * p["rho"] * p["cp"] + (1 - phi) * bf["rho"] * bf["cp"]) / rho
    kp, kb = p["k"], bf["k"]
    k = kb * (kp + 2 * kb + 2 * phi * (kp - kb)) / (kp + 2 * kb - phi * (kp - kb))
    mu = bf["mu"] / (1 - phi) ** 2.5
    return {"rho": rho, "cp": cp, "k": k, "mu": mu, "phi": phi}


def fluid_props(fluid, conc_pct_ww, measured=None):
    """measured: DataFrame from the Fluid_Properties sheet (optional)."""
    props = correlation_props(fluid, conc_pct_ww)
    props["source"] = "correlation"
    if measured is not None and len(measured):
        m = measured[(measured["Fluid"] == fluid) &
                     ((measured["Conc_pct_ww"].astype(float) - float(conc_pct_ww)).abs() < 1e-6)]
        if len(m):
            row = m.iloc[0]
            mapping = {"k": "k_W_mK", "mu": "mu_Pa_s", "rho": "rho_kg_m3", "cp": "cp_J_kgK"}
            used = []
            for key, col in mapping.items():
                val = row.get(col)
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    props[key] = float(val)
                    used.append(key)
            if used:
                props["source"] = "measured: " + ",".join(used)
    return props
