"""
config.py — ALL setup-specific settings live here.

>>> Before processing your real data, EDIT the sections marked "EDIT THIS". <<<
Measure them on your college setup (or ask your guide / lab staff).
"""

# ---------------------------------------------------------------------------
# 1. Experiment design (from the synopsis, Table 1)
# ---------------------------------------------------------------------------
BASE_FLUID = "Water"                 # base fluid name (change if you use water+EG etc.)
NANOFLUIDS = ["CuO", "Al2O3"]        # nanoparticle types compared
FLUIDS = [BASE_FLUID] + NANOFLUIDS

C_RATES = [0.5, 1.0, 1.5]            # battery discharge C-rate
FLOW_RATES_LPM = [1, 2, 3]           # coolant flow rate (litre/min)
CONCENTRATIONS_PCT_WW = [5, 10, 15]  # nanoparticle loading, % w/w (see README warning)

# Extra "validation" runs at in-between settings. They are NEVER used for
# training; the model must predict them blind. Best proof the model works.
VALIDATION_RUNS = [
    # (fluid, conc %w/w, flow lpm, C-rate)
    # Concentrations reuse batches you already mixed (no extra nanofluid needed).
    # If you can afford one extra batch, add e.g. ("CuO", 7.5, 2.5, 1.25) to also
    # test the model between concentrations.
    ("CuO", 10, 2.5, 1.25),
    ("CuO", 5, 1.5, 0.75),
    ("Al2O3", 10, 2.5, 1.25),
    ("Al2O3", 15, 1.5, 0.75),
    (BASE_FLUID, 0, 2.5, 1.25),
    (BASE_FLUID, 0, 1.5, 0.75),
]

READING_INTERVAL_MIN = 5             # how often you note down readings (minutes)

# ---------------------------------------------------------------------------
# 2. Thermocouple map  — EDIT THIS to match where your 15 TCs are glued
# ---------------------------------------------------------------------------
N_THERMOCOUPLES = 15
CELL_TCS = [f"T{i}" for i in range(1, 13)]   # T1..T12 on battery cell surfaces
COOLANT_IN_TC = "T13"                         # coolant at plate inlet
COOLANT_OUT_TC = "T14"                        # coolant at plate outlet
AMBIENT_TC = "T15"                            # room air

# OPTIONAL: thermocouples glued on the cooling-plate wall (not the cells).
# If you have them, list them here and h / Nu use the real wall temperature.
# If empty, the average cell temperature is used -> an "apparent/overall" h
# (lower than the true channel h). Say which one you used in the report.
PLATE_WALL_TCS = []

# ---------------------------------------------------------------------------
# 3. Cooling-channel geometry — EDIT THIS (placeholders!)
# ---------------------------------------------------------------------------
CHANNEL_WIDTH_M = 0.005      # serpentine channel width  (5 mm)  <-- measure
CHANNEL_HEIGHT_M = 0.003     # channel depth             (3 mm)  <-- measure
CHANNEL_LENGTH_M = 1.20      # total serpentine length   (1.2 m) <-- measure

# Heat-transfer area between coolant and plate (wetted perimeter x length).
# If your guide prefers the plate–cell contact area instead, put that number here.
HEAT_TRANSFER_AREA_M2 = None   # None = auto: 2*(w+h)*L

# Fraction of the run (at the end) used as the "quasi-steady" window for
# coolant temperature rise, Q, h and Nu.
STEADY_WINDOW_FRACTION = 0.30

# ---------------------------------------------------------------------------
# 4. Material properties (literature values at ~30 °C) — check with your guide
# ---------------------------------------------------------------------------
BASE_FLUID_PROPS = {   # water at ~30 °C
    "rho": 995.7,      # kg/m3
    "cp": 4178.0,      # J/kg.K
    "k": 0.615,        # W/m.K
    "mu": 7.98e-4,     # Pa.s
}
PARTICLE_PROPS = {
    "CuO":  {"rho": 6320.0, "cp": 551.0, "k": 33.0},   # copper(II) oxide
    "Al2O3": {"rho": 3970.0, "cp": 765.0, "k": 40.0},  # alumina (aluminium oxide)
}

# ---------------------------------------------------------------------------
# 5. Paths
# ---------------------------------------------------------------------------
PROCESSED_DIR = "processed"
MODELS_DIR = "models"


def channel_geometry():
    """Return hydraulic diameter (m), cross-section area (m2), heat-transfer area (m2)."""
    w, h, L = CHANNEL_WIDTH_M, CHANNEL_HEIGHT_M, CHANNEL_LENGTH_M
    a_cross = w * h
    d_h = 4 * a_cross / (2 * (w + h))
    area = HEAT_TRANSFER_AREA_M2 if HEAT_TRANSFER_AREA_M2 else 2 * (w + h) * L
    return d_h, a_cross, area


def discharge_minutes(c_rate):
    """Nominal full-discharge time for a given C-rate."""
    return 60.0 / c_rate
