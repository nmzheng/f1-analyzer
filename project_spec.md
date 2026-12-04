# Traffic Aware F1 Telemetry Forecasting

## 1. Project Overview

We will train neural networks from scratch to predict a Formula 1 driver's future telemetry using a recent sequence of their telemetry and information about the car immediately ahead.

We will compare:
- A driver-only model using the target driver's recent telemetry.
- A traffic-aware model that also uses nearby-car information.

Four team members will own different circuits while sharing preprocessing, model architecture, training settings, and evaluation code.

This is supervised time-series forecasting. Future recorded telemetry supplies the training targets, so no manual labeling is required.

## 2. Research Questions

1. Does nearby-car information improve telemetry forecasting?
2. Is the improvement larger during close racing than during clear-air driving?
3. How well does a model trained on one circuit transfer to other circuits?
4. How does performance change as the prediction horizon increases?

We will not assume that traffic context or larger networks necessarily improve results.

## 3. Initial Scope

Include:
- Historical race sessions accessed through FastF1.
- Dry, green-flag running.
- One target driver and the car physically ahead.
- A fixed recent history window.
- Neural networks initialized with random weights.
- Offline evaluation and historical replay.

Exclude from the initial version:
- Reinforcement learning.
- Live race integration.
- Optimal driving or strategy recommendations.
- Collision or hazard claims.
- Modeling every car simultaneously.
- Pit-lane, safety-car, and red-flag sequences.

Wet-weather analysis and additional surrounding cars are optional extensions.

## 4. Team Ownership

Proposed assignments:
- Member 1: Monza
- Member 2: Monaco
- Member 3: Silverstone
- Member 4: Bahrain

Assignments are subject to a data-availability audit.

Each member owns:
- Their circuit's data audit and configuration.
- Training both model variants.
- Evaluating both variants across all four circuits.
- Learning curves, prediction plots, and failure analysis.
- Their report section and demo contribution.
- Reviewing another member's code.

Shared infrastructure should be implemented once and reused. Circuit-specific choices belong in configuration files.

Time-box shared infrastructure work equally and redistribute tasks if actual workloads differ.

## 5. Data Source and Inventory

FastF1 is the primary data source.

> **Data access (found during setup, Dec 2026):** FastF1 3.10 loads timing and telemetry from F1's live-timing server, which requires an F1 account with an active F1 TV subscription (`F1_USERNAME` / `F1_PASSWORD`). Without credentials, every race tried so far failed to load (2023 Monza; 2023 and 2024 Monaco). The race-data audit is `python -m src.f1_forecasting.manifest`, which writes `results/race_manifest.csv`.

Before training, generate a manifest containing:
- Season, event, circuit, session, and race-weekend identifier.
- Driver identifiers.
- Available telemetry channels.
- Timestamp spacing and missing-data rates.
- Usable laps, duration, and forecasting-window counts.
- Weather and track-status coverage.
- Training, validation, or test assignment.

Begin with one Monaco session and a small number of laps. Expand only after the pipeline is verified.

Choose historical years after checking availability across all four circuits. Prefer a common regulation period and comparable year coverage.

Record source attribution and review data access and reuse terms before redistributing downloaded data.

## 6. Model Inputs

### Driver-Only Model

Each input time step contains:
- Speed
- Throttle percentage
- Brake state
- RPM
- Gear
- Estimated progress around the lap

Track location and race position are different:
- Track location describes where the car is on the circuit.
- Race position describes its ranking, such as P1 or P10.

Store raw track coordinates for inspection. Prefer a consistent track-progress representation over unrelated circuit coordinate systems for the initial cross-circuit model.

Document how track progress is calculated. Any learned track representation must use training data only.

### Traffic-Aware Model

Use the same driver inputs, plus:
- Estimated distance to the car physically ahead.
- That car's speed.
- Relative speed between the two cars.
- That car's throttle, brake, RPM, and gear.
- A validity indicator for nearby-car information.

The car physically ahead may differ from the driver immediately ahead in race order.

Do not represent unavailable nearby-car information as a genuine zero-distance measurement.

Both model variants must use the same track-location information.

## 7. Prediction Targets

Implement two stages.

### Stage A: Verify the Pipeline

Predict the target driver's future speed sequence.

### Stage B: Extend to Multiple Outputs

Predict future:
- Speed
- Throttle
- RPM
- Brake state
- Gear

Speed, throttle, and RPM are continuous outputs.
Brake is a binary classification output.
Gear is a categorical output.

Track coordinates and race position are not required prediction targets.

## 8. Sequence Definition

Proposed starting settings:
- Input history: 10 seconds
- Resampling frequency: 4 Hz
- Input length: 40 time steps
- Primary forecast horizon: 2 seconds
- Primary output length: 8 time steps
- Secondary forecast horizon: 5 seconds
- Training-window stride: 1 second

These are pilot settings. Inspect actual timestamp spacing before freezing them.

Resampling standardizes alignment; it does not create additional sensor information.

## 9. Data Processing Rules

1. Assign complete race weekends to partitions before constructing windows.
2. Process each driver's telemetry in timestamp order.
3. Align channels and surrounding-car observations causally.
4. Use only readings available at or before each input timestamp.
5. Reject sequences with excessive missing data or long gaps.
6. Reject sequences crossing pit events or excluded track conditions.
7. Keep each example within one driver, lap, and session.
8. Fit preprocessing statistics using training data only.
9. Save preprocessing parameters with each model.
10. Log how many examples each filter removes.

Start with causal forward filling and a configurable maximum observation age.

Do not interpolate future readings into input features.

If the car-ahead identity changes within the input history, reset its history or reject the affected window in the first version. Never combine different cars into an apparently continuous telemetry sequence.

Do not filter examples based on future car-ahead identity when forecasting the target driver's telemetry.

Audit calculated features for hidden use of future observations. Document retrospective features that cannot be computed causally.

## 10. Model Architecture

Use a shared PyTorch LSTM architecture:
- Two recurrent layers.
- Initial hidden size of 64.
- Dropout between recurrent layers.
- Final hidden representation passed to prediction heads.
- Direct prediction of the complete future interval.

For multichannel forecasting:
- A regression head predicts continuous channels.
- A binary classification head predicts braking.
- A categorical classification head predicts gear.

Scale continuous targets using training statistics.

Combine regression and classification losses using explicit, documented weights.

Both model variants must use the same recurrent backbone and training budget. Document the parameter-count difference introduced by additional inputs.

All weights must be initialized from scratch.

## 11. Baselines

Implement these before training neural networks:
- Persistence: repeat the latest observed continuous value.
- Linear extrapolation: extend a recent trend for continuous channels.
- State persistence: retain the latest brake state and gear.

Baselines must use the same test examples and forecast horizons as the neural networks.

## 12. Training and Fair Comparison

Use shared settings for:
- Optimizer
- Batch size
- Learning rate
- Early stopping
- Maximum epochs
- Hyperparameter search budget

For each circuit:
- Train a driver-only model.
- Train a traffic-aware model.
- Use identical training and evaluation examples for the main paired comparison.
- Match tuning and compute budgets.
- Record random seeds and configurations.
- Select checkpoints using validation data only.

Keep a common maximum training-data budget across circuits. Report actual data volumes and training time.

Fit each specialist model's preprocessing using its training circuit only. Apply that saved preprocessing unchanged when evaluating other circuits.

Complete one run of every required model before adding repeat seeds or larger architectures.

## 13. Evaluation

Hold out entire race weekends.

Never randomly split overlapping telemetry windows.

Select models using validation data. Keep final test data untouched until configurations are frozen.

Evaluate every circuit specialist on the same four frozen circuit test sets.

Produce separate 4-by-4 matrices for:
1. Driver-only performance.
2. Traffic-aware performance.
3. Improvement from traffic context.

Rows represent training circuits.
Columns represent test circuits.

Metrics:
- Speed, throttle, and RPM: MAE and RMSE in original units.
- Brake: precision, recall, F1, and class counts.
- Gear: accuracy and confusion matrix.

Report errors separately by forecast horizon.

Also compare:
- Close traffic versus clear air.
- Braking versus acceleration.
- Individual sessions and drivers.

Define traffic-group thresholds before final testing.

Compare improvements within the same test circuit. Raw errors across different circuits do not establish which model is best.

Report per-session results so long sessions do not silently dominate the aggregate.

Do not treat overlapping windows as independent racing situations. If estimating uncertainty, group or resample by race weekend where sufficient weekends exist.

## 14. Repository Structure

f1-forecasting/
├── PROJECT_SPEC.md
├── README.md
├── pyproject.toml
├── uv.lock
├── configs/
│   ├── monaco.yaml
│   ├── monza.yaml
│   ├── silverstone.yaml
│   └── bahrain.yaml
├── src/
│   └── f1_forecasting/
│       ├── __init__.py
│       ├── download.py
│       ├── preprocess.py
│       ├── windows.py
│       ├── baselines.py
│       ├── model.py
│       ├── train.py
│       └── evaluate.py
├── notebooks/
│   └── monaco_exploration.ipynb
├── tests/
├── data/
├── checkpoints/
├── results/
└── app/

Use Python modules for reusable code and notebooks for exploration.

Ignore downloaded datasets, caches, virtual environments, credentials, and large checkpoints in ordinary Git history.

Commit small manifests, configurations, metrics, and plots.

## 15. Required Checks

Before substantial training, verify:
- Training, validation, and test weekends are disjoint.
- Inputs contain no observations after the prediction cutoff.
- Targets occur strictly after the cutoff.
- Windows do not cross driver, lap, or session boundaries.
- Nearby-car history does not silently switch identities.
- Scalers are fitted only on training data.
- Tensor shapes and channel order are correct.
- Saved models reproduce predictions after loading.
- Both model variants use identical evaluation examples.

Plot several complete examples manually to verify alignment.

## 16. Monaco Starting Milestone

The Monaco owner should first deliver:
1. A script downloading and caching one Monaco race session.
2. A data-quality summary.
3. Telemetry plots for one driver and the car ahead.
4. A verified sample of forecasting windows.
5. Persistence-baseline results.
6. A tiny LSTM run that can train, save, reload, and predict.

Expand to additional weekends and multichannel outputs only after this milestone works.

## 17. GitHub Workflow

- Keep the main branch runnable.
- Use individual feature or experiment branches.
- Submit small pull requests with one teammate review.
- Agree before changing shared schemas or interfaces.
- Track tasks using issues with an owner and acceptance condition.
- Pin dependencies and commit the lockfile.
- Record the Git commit for every training run.
- Hold brief check-ins about blockers and shared changes.

## 18. Final Deliverables

- Reproducible acquisition and preprocessing scripts.
- Frozen data manifests and experiment configurations.
- Driver-only and traffic-aware models for each circuit.
- Baseline comparisons and cross-circuit matrices.
- Learning curves and representative failure cases.
- A historical-replay demo comparing predictions with actual telemetry.
- A report explaining results, limitations, and whether traffic context helped.

Success means completing a trustworthy experiment. A finding that traffic context does not improve predictions is valid if the comparison is fair.

## 19. Instructions for the Coding Assistant

- Implement one milestone at a time.
- Inspect existing code before creating overlapping functionality.
- Keep circuit-specific choices in configuration files.
- Build shared preprocessing and evaluation functions.
- Do not fabricate data availability, metrics, or successful execution.
- Distinguish generated code from code that has been run.
- Explain assumptions and important implementation choices.
- Prioritize causal alignment, leakage prevention, and reproducibility.
- Preserve the agreed task unless the team explicitly changes it.
- Start with the Monaco data audit, not the complete training system.