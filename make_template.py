"""
make_template.py — creates the Excel file you fill in during the experiments.

    python make_template.py            -> data/BTMS_experiment_data.xlsx

Sheets:
  How_to_fill       instructions + thermocouple map + example
  Run_Log           one row per experiment run (settings pre-filled, you fill the yellow cells)
  Readings          one row per reading time per run (times pre-filled, you fill the temperatures)
  Fluid_Properties  OPTIONAL measured k / viscosity / density / cp of each fluid
"""
import random

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

import config as C

FONT = "Arial"
HEADER_FILL = PatternFill("solid", fgColor="1F4E78")
FIXED_FILL = PatternFill("solid", fgColor="E7E6E6")    # pre-filled, don't edit
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")    # you fill these
VALID_FILL = PatternFill("solid", fgColor="DDEBF7")    # validation-run rows
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

RUN_LOG_FIXED = ["Run_ID", "Purpose", "Fluid", "Conc_pct_ww", "Flow_set_lpm", "C_rate"]
RUN_LOG_INPUT = ["Flow_actual_lpm", "Date", "Ambient_start_C", "Status", "Notes"]
TC_COLS = [f"T{i}" for i in range(1, C.N_THERMOCOUPLES + 1)]
READ_FIXED = ["Run_ID", "Time_min"]
READ_INPUT = TC_COLS + ["P_in_kPa", "P_out_kPa", "Voltage_V", "Current_A"]
PROP_COLS = ["Fluid", "Conc_pct_ww", "k_W_mK", "mu_Pa_s", "rho_kg_m3", "cp_J_kgK", "Source_or_Notes"]


# ---------------------------------------------------------------------------
# Run plan
# ---------------------------------------------------------------------------
def plan_runs(seed=42):
    """Full-factorial plan, grouped by fluid+concentration (so you only mix each
    nanofluid once), randomised inside each group, then validation runs."""
    rng = random.Random(seed)
    rows = []
    groups = [(C.BASE_FLUID, 0)] + [(f, c) for f in C.NANOFLUIDS for c in C.CONCENTRATIONS_PCT_WW]
    for fluid, conc in groups:
        combos = [(q, cr) for q in C.FLOW_RATES_LPM for cr in C.C_RATES]
        rng.shuffle(combos)
        for q, cr in combos:
            rows.append(("Train", fluid, conc, q, cr))
    for fluid, conc, q, cr in C.VALIDATION_RUNS:
        rows.append(("Validation", fluid, conc, q, cr))

    df = pd.DataFrame(rows, columns=["Purpose", "Fluid", "Conc_pct_ww", "Flow_set_lpm", "C_rate"])
    df.insert(0, "Run_ID", [f"R{i:02d}" for i in range(1, len(df) + 1)])
    for col in RUN_LOG_INPUT:
        df[col] = None
    df["Status"] = "Planned"
    return df


def blank_readings(run_log):
    rows = []
    for _, r in run_log.iterrows():
        dur = C.discharge_minutes(r["C_rate"])
        t = 0
        while t <= dur + 1e-9:
            rows.append({"Run_ID": r["Run_ID"], "Time_min": t})
            t += C.READING_INTERVAL_MIN
    df = pd.DataFrame(rows)
    for col in READ_INPUT:
        df[col] = None
    return df


def blank_properties():
    rows = [(C.BASE_FLUID, 0)] + [(f, c) for f in C.NANOFLUIDS for c in C.CONCENTRATIONS_PCT_WW]
    df = pd.DataFrame(rows, columns=["Fluid", "Conc_pct_ww"])
    for col in PROP_COLS[2:]:
        df[col] = None
    return df


# ---------------------------------------------------------------------------
# Excel writing
# ---------------------------------------------------------------------------
def _style_header(ws, ncols):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=1, column=c)
        cell.font = Font(name=FONT, bold=True, color="FFFFFF")
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = BORDER
    ws.row_dimensions[1].height = 30
    ws.freeze_panes = "A2"


def _write_table(ws, df, fixed_cols, input_cols, row_fill_fn=None, widths=None):
    cols = list(df.columns)
    ws.append(cols)
    _style_header(ws, len(cols))
    for i, rec in enumerate(df.itertuples(index=False), start=2):
        special = row_fill_fn(rec) if row_fill_fn else None
        for j, val in enumerate(rec, start=1):
            if isinstance(val, float) and pd.isna(val):
                val = None
            cell = ws.cell(row=i, column=j, value=val)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            name = cols[j - 1]
            if name in fixed_cols:
                cell.fill = special or FIXED_FILL
            elif name in input_cols:
                cell.fill = INPUT_FILL
    for j, name in enumerate(cols, start=1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(name, 11)


def write_workbook(run_log, readings, props, path, demo=False):
    wb = Workbook()

    # --- How_to_fill ------------------------------------------------------
    ws = wb.active
    ws.title = "How_to_fill"
    lines = [
        ("BTMS nanofluid experiment — data recording sheet", True),
        ("Serpentine-channel liquid cooling | CuO vs fused silica (SiO2) nanofluids", False),
        ("", False),
    ]
    if demo:
        lines.insert(0, ("!!! DEMO FILE — SYNTHETIC NUMBERS, NOT REAL MEASUREMENTS. DO NOT USE IN THE REPORT !!!", True))
    lines += [
        ("Colour legend", True),
        ("Grey cells  = pre-filled run settings. Do NOT change them.", False),
        ("Yellow cells = you fill these during / after each run.", False),
        ("Blue rows   = validation runs (in-between settings, never used for training).", False),
        ("", False),
        ("Steps for every run", True),
        ("1. In Run_Log, find the next run with Status = Planned. Set the flow rate and C-rate shown.", False),
        ("2. Note the actual rotameter flow rate (Flow_actual_lpm), date and room temperature.", False),
        (f"3. In Readings, every {C.READING_INTERVAL_MIN} min type all 15 thermocouple values (°C) and both pressure gauges (kPa).", False),
        ("   Time rows are already created. If the battery hits cut-off voltage early, leave the remaining rows blank.", False),
        ("4. When the run is finished, set Status = Done. A bad run (leak, TC fell off, power cut): Status = Discard + reason in Notes.", False),
        ("5. Repeating a run: add a new row at the bottom of Run_Log with a new Run_ID (e.g. R70) and the same settings,", False),
        ("   then add its rows in Readings with that Run_ID.", False),
        ("6. Do not rename sheets or column headers — the Python code reads them by name.", False),
        ("", False),
        ("Units", True),
        ("Temperatures °C | Pressure kPa (gauge) | Flow litre/min | Time minutes from start of discharge | Concentration % w/w", False),
        ("Pressure from a U-tube manometer: kPa = mm Hg x 0.1333 ; kPa = mm H2O x 0.00981", False),
        ("Only one differential gauge? Put its reading in P_in_kPa and 0 in P_out_kPa.", False),
        ("", False),
        ("Thermocouple map (change in config.py if yours differs)", True),
        (f"Battery cell surfaces: {', '.join(C.CELL_TCS)}", False),
        (f"Coolant inlet: {C.COOLANT_IN_TC} | Coolant outlet: {C.COOLANT_OUT_TC} | Ambient air: {C.AMBIENT_TC}", False),
        ("", False),
        ("Fluid_Properties sheet (optional)", True),
        ("If the lab measures thermal conductivity, viscosity, density or cp of your nanofluids, enter them there.", False),
        ("Blank cells are filled automatically from standard correlations (Maxwell, Brinkman, mixing rule).", False),
        ("", False),
        ("Example: how 2 rows of the Readings sheet should look (values are only an example)", True),
    ]
    for text, bold in lines:
        ws.append([text])
        ws.cell(row=ws.max_row, column=1).font = Font(name=FONT, bold=bold, size=12 if bold else 10,
                                                      color="C00000" if text.startswith("!!!") else "000000")
    ex_head = ["Run_ID", "Time_min"] + TC_COLS + ["P_in_kPa", "P_out_kPa", "Voltage_V", "Current_A"]
    ex_rows = [
        ["R01", 0] + [30.1, 30.0, 30.2, 30.1, 30.0, 30.1, 30.2, 30.0, 30.1, 30.1, 30.0, 30.2, 29.8, 29.9, 30.0] + [12.4, 4.1, 12.6, 2.6],
        ["R01", 5] + [31.4, 31.9, 32.3, 32.6, 32.1, 32.8, 33.0, 32.7, 33.2, 33.4, 33.1, 33.5, 29.9, 30.6, 30.1] + [12.4, 4.0, 12.3, 2.6],
    ]
    ws.append(ex_head)
    hr = ws.max_row
    for j in range(1, len(ex_head) + 1):
        c = ws.cell(row=hr, column=j)
        c.font = Font(name=FONT, bold=True, size=9)
        c.fill = FIXED_FILL
        c.border = BORDER
    for er in ex_rows:
        ws.append(er)
        for j in range(1, len(er) + 1):
            c = ws.cell(row=ws.max_row, column=j)
            c.font = Font(name=FONT, size=9, italic=True, color="7F7F7F")
            c.border = BORDER
    ws.column_dimensions["A"].width = 12

    # --- Run_Log ----------------------------------------------------------
    ws = wb.create_sheet("Run_Log")
    _write_table(
        ws, run_log, RUN_LOG_FIXED, RUN_LOG_INPUT,
        row_fill_fn=lambda rec: VALID_FILL if rec.Purpose == "Validation" else None,
        widths={"Run_ID": 8, "Purpose": 11, "Fluid": 9, "Notes": 40, "Date": 12, "Status": 11},
    )
    dv = DataValidation(type="list", formula1='"Planned,Done,Discard"', allow_blank=True)
    ws.add_data_validation(dv)
    status_col = get_column_letter(list(run_log.columns).index("Status") + 1)
    dv.add(f"{status_col}2:{status_col}500")
    ws["D1"].comment = Comment("Nanoparticle loading in % by weight (w/w). 0 for the base fluid.", "template")
    ws["G1"].comment = Comment("Flow rate actually shown on the rotameter. Leave blank = same as set value.", "template")

    # --- Readings ---------------------------------------------------------
    ws = wb.create_sheet("Readings")
    _write_table(ws, readings, READ_FIXED, READ_INPUT, widths={"Run_ID": 8, "Time_min": 9})
    for name, txt in [(C.COOLANT_IN_TC, "Coolant inlet"), (C.COOLANT_OUT_TC, "Coolant outlet"), (C.AMBIENT_TC, "Ambient air")]:
        idx = list(readings.columns).index(name) + 1
        ws.cell(row=1, column=idx).comment = Comment(txt, "template")

    # --- Fluid_Properties -------------------------------------------------
    ws = wb.create_sheet("Fluid_Properties")
    _write_table(ws, props, ["Fluid", "Conc_pct_ww"], PROP_COLS[2:],
                 widths={"Source_or_Notes": 40, "mu_Pa_s": 12})

    wb.save(path)


if __name__ == "__main__":
    runs = plan_runs()
    out = "data/BTMS_experiment_data.xlsx"
    write_workbook(runs, blank_readings(runs), blank_properties(), out)
    n_train = (runs.Purpose == "Train").sum()
    print(f"Template written: {out}  ({n_train} training runs + {len(runs) - n_train} validation runs)")
