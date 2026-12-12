# Monza speed forecasting

This is an isolated Monza adapter. It imports the team's window builder,
LSTM, scaler and training function without changing them. It does not write
shared manifests, shared result matrices, other circuits' files or existing
configuration files. Stage A only: 40 history steps predict eight future
speeds at 4 Hz. Stage B and the five-second horizon are not implemented here.

## Commands

Run from the repository root in an environment with `requirements.txt`
installed. No new packages are required by this adapter.

**Local environment limitation:** the repository pins `torch==2.15.0`,
which has no matching package for this Intel Mac/Python installation.
The Intel Mac PyTorch 2.2.2 build needs NumPy 1, while FastF1 3.10 needs
NumPy 2. The existing dependency file has not been changed. This machine uses
separate temporary runtimes sharing the prepared CSVs: Python 3.14/FastF1 3.10
for downloads, and Python 3.12/PyTorch 2.2.2/NumPy 1.26/pandas 2.3 for training
and model serving. Both runtimes have been checked; authenticated real-race
downloads work. Their locations are `/private/tmp/f1-monza-data-current`
and `/private/tmp/f1-monza-training-current`. Temporary environments may need
recreating after system cleanup.

```bash
# Start here: inspect the audit before proceeding to the full experiment.
python -m src.monza.prepare --years 2023

# Add the remaining training and validation weekends.
python -m src.monza.prepare --years 2022 2024

# Train both variants; never reads 2025 during fitting.
python -m src.monza.train --run monza-seed0 --seed 0

# Prepare 2025 only when ready for final held-out evaluation.
# Run after choosing settings on validation, not repeatedly for tuning.
python -m src.monza.prepare --years 2025
python -m src.monza.evaluate --run monza-seed0

python -m pytest tests/test_monza_pipeline.py
```

The proposed split is 2022–23 training, 2024 validation, 2025 testing. Data
availability and quality must be audited before treating it as the final
experiment. The 2023 pilot prepares data; it cannot produce a full training
result by itself. If a weekend cannot load, preparation writes an error audit
and exits unsuccessfully. It never substitutes synthetic data. FastF1 handles
authentication; if access is denied, resolve that through FastF1 rather than
placing credentials in source files.

## What preparation does

Loads race car telemetry, position status, weather and flag data. Target
laps must be accurate, not generated, entirely green, and neither in-laps
nor out-laps. Weather must be known and dry throughout the sampled lap.
Samples outside the track or with missing/stale telemetry remain holes, so
the shared window builder rejects affected examples rather than bridging
the missing interval. Throttle outside 0–100, invalid brake/gear values, and
implausible speeds become missing values.

Only original car samples are used. Every 250 ms, the adapter takes the
latest observation at or before that time, at most 0.5 s old. Position
status is also backward aligned with that age bound; weather has a 90 s
coverage bound. Distance uses past and current speeds integrated from the
lap start. Progress divides by a fixed 5,793 m Monza circuit length, never
by the final distance of the current lap. A long speed gap invalidates
distance until the next lap boundary.

**Traffic is an approximation that needs a real-data visual audit.** At
each grid time, the adapter estimates every available car's progress from
its own lap's integrated speed, computes forward gaps around the circuit,
and picks the smallest positive gap. This includes lapped cars and does not
use race classification. Candidate cars need fresh telemetry and an on-track
position status and must be outside known pit intervals. Their telemetry
is aligned backward to the same prediction-input time.

This deliberately avoids FastF1's merged/interpolated telemetry and
`add_driver_ahead()` in the model input path. The implementation of that
derived feature is not assumed to be strictly causal. See the upstream
[FastF1 source](https://github.com/theOehrly/Fast-F1/blob/main/fastf1/core.py).
Speed integration can drift and disagree across cars, particularly around
lap boundaries. It is not a verified measurement of aerodynamic proximity;
validate identities/gaps against real race traces before reporting a traffic
benefit. Whole-lap accuracy and flag filters are retrospective dataset
eligibility decisions, not input features or a claim of live deployment.

Missing traffic uses zeros **with validity 0**, as required by the current
shared builder; zero is never marked as a valid zero-metre gap. All eight
traffic channels are included. Identity changes within input history cause
rejection; future identity does not affect acceptance. The traffic windows
are built once and the driver-only version uses their first six channels,
ensuring identical examples and labels for the comparison. Consequently,
driver-only scores describe this paired subset, not all available windows.

## Training and evaluation

Both variants use the shared two-layer LSTM: hidden size 64, dropout 0.1,
Adam at 0.001, batch size 128, up to 50 epochs, and early stopping after
five epochs without improvement in validation MAE. Inputs and speed targets
are normalized using training data only. The best validation checkpoint
is saved and reloaded to check prediction agreement. `--max-epochs` can
lower the epoch cap for debugging; record those runs separately.

Audited CSV hashes are checked before use. Run records include dataset
hashes, seed, git commit/dirty status, counts, rejection reasons, training
settings, package versions, source-file hashes and checkpoint hashes.
A dirty working tree is explicitly recorded;
commit the reviewed implementation before a reportable run. Incomplete
runs cannot be evaluated. Existing prepared CSVs and run directories are
not overwritten; use new run names. Preparation's small per-year audit is
updated when retrying a failed download.

Test evaluation reports MAE/RMSE across all eight forecast steps, separate
metrics at the two-second endpoint, and MAE by step. Persistence repeats the
last observed speed and is scored on exactly the same examples. A plot shows
the first test example; it is illustrative, not a hand-picked best result.
Do not tune settings on test scores. The command refuses to overwrite an
existing test evaluation, but cannot prevent running new experiments against
the same test set.

## Outputs

### Local recorded-data run — 12 December 2026

Run `monza-real-seed0-20261212` completed both 50-epoch fits from scratch.
Training uses 742 paired windows from 2022–23; validation uses 607 from 2024.
The 2025 test race was not downloaded or evaluated for this run.

| Forecaster | 2024 validation MAE, all eight steps (km/h) | Saved epoch |
|---|---:|---:|
| Constant-speed persistence | 26.661 | — |
| Driver-only LSTM | 9.851 | 49 |
| Traffic-aware LSTM | 10.059 | 50 |

Traffic inputs did not improve this single-seed validation comparison.
These are checkpoint-selection scores on a small, overlapping, heavily
filtered subset, not held-out test results. Missing/stale driver channels
or integrated progress rejected 116,250 training candidates; changing
car-ahead identity rejected another 5,142. Estimated traffic gaps still
need validation against real race traces before claiming a traffic benefit.
The run records the dirty source state and source hashes.

Serve these actual saved weights on this Intel Mac:

```bash
MPLCONFIGDIR=/private/tmp/f1-monza-matplotlib OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  /private/tmp/f1-monza-training-current/bin/python -m src.monza.simulate \
  --run monza-real-seed0-20261212
```

Open `http://127.0.0.1:8765`. The browser selects trained mode automatically.
Its telemetry remains synthetic; the model weights and scalers come from
the recorded-data training run.

| Location | Contents |
|---|---|
| `data/monza/cache/` | FastF1 download cache |
| `data/monza/<year>.csv` | Prepared, unscaled telemetry |
| `results/monza/audit_<year>.json` | Data quality, provenance, or download error |
| `checkpoints/monza/<run>/` | Driver-only and traffic-aware checkpoints |
| `results/monza/<run>/run.json` | Paired training records |
| `results/monza/<run>/test/` | Metrics, predictions, example identifiers, plot |

Downloaded CSVs, caches, checkpoints and prediction arrays are already
covered by the repository's existing ignore rules. Copy the checkpoint
folder separately when moving this local run to another machine; Git alone
does not include the weights. Tests use constructed telemetry, separate
from the recorded-data run above.


## Interactive race demo

The Monza-only playground has a slide-inspired white, charcoal and red console,
a short red-car entrance/start sequence, three adjustable opponents, and a
simulator-controlled passing lane. The track shows cars only; future speed
predictions appear in the collapsed chart. **Clear track** means no car is
within 300 m ahead in either lane. Missing traffic uses zero-filled channels
with the availability flag off. This range is a simulation rule; recorded
training traffic used a different availability rule. The LSTM predicts speed,
while simulator rules select passing and steering behavior. See
`app/monza_sim/README.md` for how to run and use the console.
