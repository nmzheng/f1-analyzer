# F1 Telemetry Forecasting

AIM Labs Project: Amy Kuang, Christopher Kwong, Zoe Mehta, Nicole Zheng

Forecast a driver's next 2 s of telemetry from the previous 10 s of race data, and test whether information about the car physically ahead (traffic-aware model) beats the driver's own telemetry alone (driver-only model). Each member owns one circuit; every model is evaluated on all four. See [project_spec.md](project_spec.md).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # tested with Python 3.14.2
```

### F1 account (required for downloads)

FastF1 3.10 gets timing and telemetry from F1's live-timing server, which requires an F1 account with an **active F1 TV subscription**. Without one, every race fails to load (see `results/fastf1_session_manifest.json`: 401 from livetiming, 404 from the mirror).

```bash
export F1_USERNAME="you@example.com"
export F1_PASSWORD="..."
# or sign in once interactively:  python -m fastf1 auth f1tv
```

Never commit credentials. Downloads are cached in `data/cache/` (git-ignored), so each race downloads only once. Finished lap tables, including the slow car-ahead step (about 150 s per race), are cached in `data/lap_tables/`. Training, failure analysis, replay export, the window audit and Stage 4 all reuse them.

## Data (race sessions only)

```bash
# Feasibility check: one race loads (Monaco, then the British GP)
python -m src.f1_forecasting.download

# Race-data audit. Pilot with one race first, then everything.
python -m src.f1_forecasting.manifest --circuits Monza --seasons 2023
python -m src.f1_forecasting.manifest

# Circuit layout plus speed/throttle/brake trace for one lap
python -m src.f1_forecasting.plot_circuit --circuit Monza --season 2023 --driver VER
```

`results/race_manifest.csv` has one row per season, circuit and driver. It records:
- the laps left after each filter (complete → green flag → no pit → dry)
- usable duration
- telemetry cadence (`median_dt_s`, `max_gap_s`)
- missingness per channel
- weather coverage
- an upper-bound window count (`candidate_windows_est`), before the gap, pit, missing-data and traffic rejections in `windows.py`

Races that fail get `status=error`. Re-running for a subset replaces only those rows, so each member can audit their own circuit and commit the merged file. The split years in `SPLITS` in `manifest.py` (2022–23 train, 2024 validation, 2025 test) are a **proposal**; the team picks the final years after the audit. Car-ahead (traffic) coverage is not in the manifest yet.

## Training and evaluation

```bash
python -m src.f1_forecasting.train --smoke                 # synthetic smoke run, 2 epochs
python -m src.f1_forecasting.train --circuit Silverstone   # 2022-2023 train, 2024 validation; 2025 is not loaded
python -m src.evaluate                         # scoring / matrix export

# Equal training budgets: cap at the smallest circuit's training-window count, per variant.
# The subsample is balanced across weekends, then drivers, uses a fixed seed independent of
# --seed, and its window ids are written to results/<circuit>/<circuit>_<variant>_train_windows.csv.gz (tracked).
python -m src.f1_forecasting.train --circuit Bahrain --variant driver-only   --seed 0 --max-train-windows 91887
python -m src.f1_forecasting.train --circuit Bahrain --variant traffic-aware --seed 0 --max-train-windows 87349
python -m src.f1_forecasting.plot_learning_curves --circuit Bahrain --seed 0  # results/bahrain/learning_curves_seed0.png
# Validation failure plots: error by horizon and braking/steady/accelerating phase, by driver,
# and the 3 worst windows of each model. Loads the validation season only; scores both saved checkpoints.
python -m src.f1_forecasting.failure_analysis --circuit Bahrain --seed 0
```

Each recorded run writes `results/<circuit>/<variant>_seed<seed>_validation.json` (and the same record next to the checkpoint). Beyond the settings and per-epoch curve, it records: git commit, dirty flag, hashes of the working diff and of new code files (on a dirty tree the source itself is saved to `results/<circuit>/<variant>_seed<seed>_source_snapshot.tar.gz`; commit before long runs so this is not needed), library versions and hardware (`run_environment`), training and whole-pipeline wall time, and validation MAE at 0.5 s, 1 s and 2 s for the model, persistence and linear extrapolation.

## Window checks (before training a circuit)

```bash
# Laps removed by each lap-level filter (from results/race_manifest.csv), real window
# counts and window-level rejections for both variants, car-ahead coverage, validation baselines
python -m src.f1_forecasting.window_audit --circuit Bahrain        # writes results/bahrain/window_audit.json
# Rebuild every kept window (and, with --car-ahead, every car-ahead value) from raw readings; plot one lap
python -m src.f1_forecasting.plot_windows --circuit Bahrain --season 2023 --car-ahead
```

Both load train and validation seasons only; the test season is refused. Only `final_evaluate run` can read it, and only with a freeze that still verifies.

## Demo (historical replay)

```bash
# Precompute forecasts for one race from saved checkpoints (train/val seasons only for now)
python -m src.f1_forecasting.replay --test-circuit Bahrain --season 2024 \
    --driver-only checkpoints/monza_driver-only_seed0.pt \
    --traffic-aware checkpoints/monza_traffic-aware_seed0.pt
python -m src.f1_forecasting.replay --fixture      # labeled synthetic file, no FastF1 needed
streamlit run app/streamlit_app.py
```

Replay files go to `results/demo/` (`*.npz` is git-ignored). A replay file is a superset of the `save_predictions` contract, so `python -m src.evaluate <replay.npz>` scores it. The matrix view reads every `results/*/error_matrix_long.csv` and refuses duplicate cells.

Matrix rows do not record the split. Score a train or validation replay with `--out` pointing outside `results/` (for example `--out /tmp/val_check`), or its numbers will appear in the 4×4 view as if they were test cells. Only test-season replays belong in `results/` matrices.

## Final evaluation (Stage 4, test season 2025)

```bash
# 1. Freeze. Reads no test race. Records sha256 of src/**/*.py, configs/*.yaml,
#    requirements.txt and every checkpoint to be scored, plus the effective settings.
python -m src.f1_forecasting.final_evaluate freeze --owner Bahrain --row-seed 0 \
    --column Monza:0 --column Monza:1 --column Monza:2
python -m src.f1_forecasting.final_evaluate verify --owner Bahrain
# 2. Score. Re-verifies the freeze; laps.load_race_lap_table verifies it again before reading 2025.
python -m src.f1_forecasting.final_evaluate run --owner Bahrain
```

- `--row-seed` scores the owner's driver-only + traffic-aware pair on all four test races (the owner's row). `--column CIRCUIT:SEED` scores another circuit's pair on the owner's test race (the owner's column).
- The freeze lives at `results/<owner>/stage4_freeze.json`. It is never replaced silently. `--amend "reason"` keeps the old freeze in `amendments` and records whether test results already existed. On a dirty tree, the source is also saved to `results/<owner>/stage4_source_snapshot.tar.gz`.
- Any change to a hashed file after the freeze blocks the test loader. That includes merging `main`. Commit the freeze together with the code it hashes.
- Both variants are scored on the same windows: each test race's traffic-aware windows. Each model applies its own training scaler unchanged. Persistence and linear extrapolation use the same windows.

Outputs. Everything is in `results/<owner>/test/` except the column cells' two matrix files, which go in `results/<owner>/test_column/`:

| File | Contents |
|---|---|
| `summary.md` | start here: MAE matrices, skill vs persistence and vs the track profile, MAE at 0.5 s, 1 s and 2 s, window counts |
| `metrics.csv` | every number, one row per session (with one race per test season, a session row is the cell). Columns: job, window set (`paired` = traffic-aware windows, both variants; `own` = driver-only windows), forecast (models and references), slice (`all`; `traffic_group` close ≤ 1 s / intermediate / clear air > 2 s or none; `phase` braking / steady / accelerating; `driver`), horizon (full and every 0.25 s step for `all`, full for slices), MAE, RMSE, `skill_vs_*` = 1 − MAE / reference MAE, window count. Reference rows (`role=reference`) are listed once per test race |
| `error_matrix_long.csv`, `error_matrix_improvement_long.csv` | the shared matrix contract (paired windows) that the demo's 4×4 view reads |
| `test_windows_<owner>_2025[_driver_only].csv.gz` | the owner's frozen test windows; every test race's window-id sha256 is in `stage4_run.json` |
| `stage4_run.json` | freeze hash, windows, rejections, track-profile laps, environment, timing |

Test replays (`split=test`) go to `results/demo/` for the Streamlit demo.

**References.** `persistence` repeats the last speed. `linear` extends the slope of the previous second. The two track-profile baselines come from the test circuit's own 2022–23 races, using the same lap filters; each is the mean speed per 10 m of lap distance. `track_profile` steps along that profile from the cutoff. `track_profile_offset` also keeps the cutoff difference between the observed speed and the profile. These two show how much of a score comes from knowing the circuit. They know the test circuit, so in a transfer cell they are a reference, not a fair competitor.

**Speed.** Finished lap tables are cached in `data/lap_tables/` (git-ignored, 20–65 MB per race). The cache key covers the code that builds a table, the FastF1 version and the reading-age limit. Old entries are not deleted automatically when that code changes, so clear the folder after editing `laps.py`, `traffic.py`, `manifest.py` or `download.py`. The test-season check runs before the cache is read. The first `run` takes about 10 minutes, mostly working out the car ahead; later runs take under a minute.

**Amendments.** The track-profile baselines, the skill scores and the own-window scoring were added after the first 2025 run. So were the efficiency changes: the lap-table cache, the faster car-ahead identity check, compressed replays and the merged output tables. The freeze's `amendments` list records each change. Checkpoints, windows and settings were not changed. Both shared matrix files and the window ids are byte-identical to the first run.

**Shared test sets.** Each test set is fully determined by the shared code and the cached race. `stage4_run.json` records the window-id sha256 of every test race scored.

**Column cells.** `results/bahrain/test_column/` holds Monza→Bahrain, scored from the local Monza checkpoints (hashes in the freeze). The matrix view refuses a cell that appears in two files.

## Tests

```bash
python -m pytest
```

## Layout

| Path | Contents |
|---|---|
| `src/f1_forecasting/download.py` | one-race feasibility check |
| `src/f1_forecasting/manifest.py` | race-data audit for all circuits and seasons |
| `src/f1_forecasting/plot_circuit.py` | circuit layout and trace plots |
| `src/f1_forecasting/windows.py` | 4 Hz resampling and causal windows |
| `src/f1_forecasting/model.py`, `train.py` | LSTM and training |
| `src/f1_forecasting/evaluate.py`, `baselines.py` | metrics, baselines, 4×4 matrix |
| `src/f1_forecasting/window_audit.py`, `plot_windows.py` | real window counts, alignment check and plots |
| `src/f1_forecasting/replay.py` | precomputed demo forecasts and matrix loading |
| `src/f1_forecasting/final_evaluate.py` | Stage 4 freeze, verification and test-season scoring |
| `app/streamlit_app.py` | Streamlit demo: forecast replay and 4×4 view |
| `configs/` | per-circuit settings (`monza.yaml`, `silverstone.yaml`, ...) |
| `results/` | small tables and plots (manifests, metrics) |
