# BTMS Nanofluid Predictor

ML + website for the major project **"Comparative study of CuO and alumina (Al₂O₃) nanofluids for
liquid cooling in a serpentine-channel Battery Thermal Management System"**
(Bhavesh Chetwani, Chirag Gupta · Guide: Dr. Rajesh Kumar · DEI Agra).

```
Lab readings (Excel)  →  process_data.py  →  train.py  →  app.py (website)
   you fill this          Q, h, Nu, exergy   5 ML models     anyone can use
```

---

## 1. What's in this folder

| File | What it is |
|---|---|
| `data/BTMS_experiment_data.xlsx` | **The sheet you fill in the lab.** All 69 runs already planned. |
| `data/DEMO_experiment_data.xlsx` | Fake filled-in data, only for testing the code. **Never use in the report.** |
| `config.py` | Your setup details: thermocouple positions, channel size, material properties. **Edit before real data.** |
| `make_template.py` | Re-creates the blank Excel sheet (if you change the plan in `config.py`). |
| `generate_demo_data.py` | Makes the fake demo data. |
| `properties.py` | Nanofluid density, cp, k, viscosity (Maxwell, Brinkman, mixing rule, or your measured values). |
| `process_data.py` | Reads the Excel file → calculates Tmax, ΔT, Q, h, Nu, Re, ΔP, pumping power and measured exergy (for comparison) for every run. |
| `exergy.py` | The exergy formulas (gained, destroyed, second-law efficiency), in one place. Used by processing, training and the website. |
| `train.py` | Trains and compares 5 ML models, saves the best one for each output. |
| `curve_model.py` | Physics-shaped model for temperature-vs-time curves (first-order heating curve + Gaussian Process). |
| `app.py` | The website (Streamlit). |
| `processed/`, `models/` | Created automatically. Currently contain **demo** results. |

---

## 2. One-time setup (Windows)

1. Install **Python 3.12 or 3.13** from python.org. Tick **"Add Python to PATH"** during install.
2. Open this folder, click the address bar, type `cmd`, press Enter.
3. Run:
   ```
   pip install -r requirements.txt
   ```

## 3. Try it now with demo data

```
python process_data.py data/DEMO_experiment_data.xlsx
python train.py
streamlit run app.py
```
The website opens in your browser (http://localhost:8501). Remember the demo data is fake: its predictions only show how the tool works.
`train.py` takes about 3–6 minutes.

---

## 4. During the experiments

Open `data/BTMS_experiment_data.xlsx` (Excel or Google Sheets — if Google Sheets, download it back as .xlsx).

**Before each run** — `Run_Log` sheet: take the next row with Status = *Planned*. Set that flow rate and C-rate.
Runs are grouped by coolant and concentration, so you mix each nanofluid batch only once.

**During the run** — `Readings` sheet: every 5 minutes, type the 15 thermocouple readings and both pressure gauge
readings into the row for that Run_ID and time (rows are already created).

**After the run** — fill `Flow_actual_lpm` (what the rotameter really showed), date, room temperature, and set
Status = *Done*. If something went wrong (leak, thermocouple came off, power cut) → Status = *Discard* and write why.

Rules:
- Don't rename sheets or column headers.
- Grey cells = don't touch. Yellow = fill.
- Blue rows (R64–R69) are **validation runs** at in-between settings. Do them at the end. The model never trains on
  them; they prove the model works on new conditions.
- Back up the Excel file (Google Drive / email to yourself) after every lab day.

---

## 5. After the experiments

1. **Edit `config.py`**: thermocouple map, channel width/height/length, and property values your guide agrees with.
2. Process:
   ```
   python process_data.py data/BTMS_experiment_data.xlsx
   ```
   **Read `processed/qc_report.txt`.** It lists missing readings and runs with unreliable values.
3. Train:
   ```
   python train.py
   ```
   It prints the best model and accuracy (R², RMSE) for every output.
4. Check the website: `streamlit run app.py`.

You can do steps 2–4 any time with partial data (e.g. after the water runs) to catch problems early.
At least ~10 finished runs are needed before training works.

---

## 6. Put the website online (free) — Streamlit Community Cloud

1. Make a free account on **github.com**. Create a new **public** repository, e.g. `btms-nanofluid-predictor`.
2. Upload everything in this folder (drag-and-drop on the GitHub page works), **including** `models/` and `processed/`.
   You can leave out `data/` if you don't want the raw Excel file public.
3. Go to **share.streamlit.io**, sign in with GitHub, click **Create app** → choose your repo, branch `main`,
   main file `app.py`. Under *Advanced settings* choose Python 3.13. Click **Deploy**.
4. You get a link like `https://btms-nanofluid-predictor.streamlit.app` — share it with anyone.

**Updating:** after re-training on new data, upload the new `models/` and `processed/` folders to GitHub.
The website updates by itself in about a minute.

> The website must use the same scikit-learn version the models were trained with. `requirements.txt` pins it — don't
> change it unless you re-train.

---

## 7. ⚠️ Read before starting the experiments

1. **Concentrations are 0.5, 1.0 and 1.5 % w/w**, the usual range in published nanofluid BTMS studies. That is
   only about 0.1–0.4 % by volume, so expect a modest improvement over water (a few to ~10 %), not a dramatic one.
   Check stability before every run (see 5). Changing the levels only needs an edit to `CONCENTRATIONS_PCT_WW` in
   `config.py` and `python make_template.py`.
2. **Coolant temperature rise will be tiny.** At 1–3 L/min water carries heat away so fast that T_out − T_in may be
   only 0.05–0.5 °C. Ordinary K-type thermocouples are only accurate to about ±0.5–1 °C, so **Q, h and Nu
   calculated from them would be mostly noise.** (The demo data shows this: the h and Nu models score much lower.)
   Exergy is even more sensitive (it scales roughly with the square of the coolant rise), so it is **not** learned
   directly: the website calculates it from the predicted coolant rise, cell temperature and ΔP. Measured exergy
   is kept only for checking that calculation, and is left blank for runs with a coolant rise below 0.3 °C.
   Fixes: use calibrated RTDs/PT100s or a differential thermocouple at inlet/outlet; calibrate both sensors together
   in the same water bath; or also compute heat generation electrically.
3. **h and Nu definition.** With no thermocouples on the cooling-plate wall, the code uses the average cell
   temperature as "wall" temperature, which gives an *apparent / overall* h (lower than the true channel h). If you
   can, glue 2–3 thermocouples on the plate and list them in `PLATE_WALL_TCS` in `config.py`. State in the report
   which definition you used.
4. **Measure the viscosity** of each nanofluid (lab viscometer). Brinkman's formula usually under-predicts it, and
   viscosity drives pressure drop, Re and exergy destruction.
5. **Stability:** fixed sonication time, surfactant if needed, and a quick settling check before every run.
6. **Title vs content:** the title says "green nanofluid", but the synopsis studies alumina (Al₂O₃). Align them.
7. **Repeat a few runs** (e.g. 3–5 settings twice). The difference between repeats = experimental uncertainty —
   the model can't be more accurate than that, and examiners like seeing it.

---

## 8. Writing the ML part of the report (outline)

- **Dataset:** N runs × 4 inputs (coolant type, concentration, flow rate, C-rate) → 8 modelled outputs (Tmax rise,
  average cell rise, ΔT, coolant rise, Q, h, Nu, ΔP — ΔP is only used for exergy and not shown on the website),
  plus 3 exergy outputs calculated from them.
  Reduced from raw thermocouple and pressure readings using the formulas in `process_data.py` (copy them).
- **Models:** second-order response surface (RSM), Gaussian Process Regression, Random Forest, Gradient Boosting,
  Artificial Neural Network (2×16 neurons).
- **Validation:** leave-one-run-out cross-validation (the right choice for small datasets), plus a blind test on
  6 validation runs at untested settings.
- **Metrics:** R², RMSE, MAE (all in `models/metrics.json`). Parity plots: website → *Model accuracy* tab.
- **Temperature curves:** each run's curve fitted to y = y₀ + A(1 − e^(−t/τ)) + B(t/t_end)³; a Gaussian Process
  then predicts (y₀, A, τ, B) from the inputs. Compared against Random Forest, Gradient Boosting and ANN with
  GroupKFold by run. Tree models score well in CV but fail at in-between C-rates — the validation runs show this.
- **Feature importance:** permutation importance (which input affects each output most).
- **Exergy (second-law) analysis:** dead state = room temperature T₀. Ex_Q = Q(1 − T₀/T_s),
  Ex_gain = ṁ·cp·[(T_out − T_in) − T₀·ln(T_out/T_in)], S_gen = ṁ·cp·ln(T_out/T_in) − Q/T_s + V̇·ΔP/T_m,
  Ex_dest = T₀·S_gen, η_II = Ex_gain/Ex_Q (kelvin throughout; `exergy.py`). Exergy is **calculated from the
  predicted** coolant rise (Q = ṁ·cp·ΔT, so energy is balanced), average cell temperature and ΔP, not learned by
  its own model. Coolant inlet = room temperature + the mean measured inlet offset. Accuracy: those leave-one-run-out predictions vs. measured exergy (`metrics.json` →
  `exergy_derived`; website → *Model accuracy*).
- **Optimisation:** grid search over the trained model to find the setting with the lowest exergy destruction
  that keeps T_max and ΔT under chosen limits (website → *Best setting by exergy*; the default T_max limit is
  the 50 °C battery limit shown on the Predict tab).
- **Limitations:** valid only inside the tested range and for this setup.
