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

Never commit credentials. Downloads are cached in `data/cache/` (git-ignored), so each race downloads only once.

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
python -m src.f1_forecasting.demo              # local page at http://127.0.0.1:8765
```

The demo shows the saved 2024 Silverstone scores and replays one lap from 2022, 2023, or 2024. It does not load 2025. The checkpoints under `checkpoints/` have to be present on this machine.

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
| `src/f1_forecasting/demo.py` | local results page and lap replay |
| `configs/` | per-circuit settings (`monza.yaml`, `silverstone.yaml`, ...) |
| `results/` | small tables and plots (manifests, metrics) |
