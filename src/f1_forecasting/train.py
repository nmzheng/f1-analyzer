"""Train the stage A speed LSTM.

Shared settings, and the defaults of :func:`train_speed_model`:

- loss: mean squared error over the 8 scaled future speeds
- optimizer: Adam, learning rate 0.001
- batch size 128
- maximum 50 epochs
- early stopping after 5 epochs without a lower in-circuit validation MAE,
  measured in km/h on the validation partition only

``--smoke`` is explicit. It keeps those defaults and caps the run at 2
epochs. The rows are a constructed 4 Hz lap table, cut by the window
builder. That table is not a FastF1 session. Every smoke artifact is
labeled synthetic.

``--circuit Silverstone`` trains on the cached train seasons and selects
the checkpoint with the validation season. ``--variant driver-only`` uses
the driver's own channels. ``--variant traffic-aware`` adds the car
physically ahead and scores the saved driver-only checkpoint on those
same kept windows. It does not train another driver-only model. The test
season is not loaded.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.train --smoke
    .venv/bin/python -m src.f1_forecasting.train --circuit Silverstone
    .venv/bin/python -m src.f1_forecasting.train --circuit Silverstone --variant traffic-aware
    .venv/bin/python -m src.f1_forecasting.train --circuit Bahrain --max-train-windows 91887
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.f1_forecasting.baselines import (
    linear_extrapolation_forecast,
    persistence_forecast,
)
from src.f1_forecasting.evaluate import (
    CANONICAL_CIRCUITS,
    POINT_HORIZONS_S,
    _horizon_index,
)
from src.f1_forecasting.laps import load_training_lap_table, training_seasons
from src.f1_forecasting.manifest import weekend_id
from src.f1_forecasting.model import (
    DRIVER_ONLY,
    DRIVER_ONLY_CHANNELS,
    DROPOUT,
    FORECAST_STEPS,
    HIDDEN_SIZE,
    INPUT_STEPS,
    MODEL_DEFINITION_VERSION,
    NUM_LAYERS,
    SAMPLE_RATE_HZ,
    TRAFFIC_AWARE,
    ChannelScaler,
    Forecaster,
    SpeedLSTM,
    SpeedScaler,
    build_speed_lstm,
    channels_for_variant,
    load_forecaster,
    parameter_count_report,
    save_checkpoint,
)
from src.f1_forecasting.windows import build_windows

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_EPOCHS = 50
DEFAULT_PATIENCE = 5
SMOKE_MAX_EPOCHS = 2
# The training-window subsample does not depend on the training seed, so
# seeds 1 and 2 train on exactly the windows seed 0 used.
TRAIN_WINDOW_SELECTION_SEED = 0


@dataclass(frozen=True)
class SyntheticRamp:
    """Windows from a constructed speed ramp. Not recorded telemetry."""

    train_inputs: np.ndarray
    train_targets: np.ndarray
    val_inputs: np.ndarray
    val_targets: np.ndarray
    channels: tuple[str, ...]
    variant: str
    data: str
    circuit: str


@dataclass
class TrainResult:
    """What one training call saved and measured."""

    checkpoint_path: Path
    forecaster: Forecaster
    config: dict
    train_mse_initial: float
    train_mse_final: float
    best_validation_mae_kmh: float
    epochs_completed: int
    log: str


def make_synthetic_ramp(
    n_train: int = 256,
    n_val: int = 64,
    *,
    variant: str = DRIVER_ONLY,
    seed: int = 0,
) -> SyntheticRamp:
    """Build a deterministic ramp large enough to train without FastF1.

    Each example is one driver window. Speed rises at a constant per-step
    rate. The 8 targets are the next speeds on that same ramp, so they sit
    strictly after the input window. Throttle, brake, RPM, gear, and lap
    progress are functions of the same clock. When the variant is
    traffic-aware, the car-ahead channels are filled and the validity flag
    is 1. Distance stays positive. This is not a race session.
    """

    if n_train < 1 or n_val < 1:
        raise ValueError("the synthetic ramp needs at least one train row and one val row")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    channels = channels_for_variant(variant)
    n_examples = n_train + n_val
    total_steps = INPUT_STEPS + FORECAST_STEPS
    inputs = np.zeros((n_examples, INPUT_STEPS, len(channels)), dtype=np.float64)
    targets = np.zeros((n_examples, FORECAST_STEPS), dtype=np.float64)
    clock = np.arange(total_steps, dtype=np.float64)
    for index in range(n_examples):
        base = 100.0 + (index % 20) * 2.5
        slope = 0.5 + (index % 7) * 0.05
        speed = base + slope * clock
        throttle = np.clip(40.0 + slope * 30.0 + 0.25 * clock, 0.0, 100.0)
        brake = np.full(total_steps, 1.0 if index % 11 == 0 else 0.0)
        rpm = 7000.0 + speed * 25.0
        gear = np.clip(np.floor(1.0 + speed / 45.0), 1.0, 8.0)
        lap_progress = np.mod(0.02 * (index + seed) + clock / 200.0, 1.0)
        series = {
            "speed": speed,
            "throttle": throttle,
            "brake": brake,
            "rpm": rpm,
            "gear": gear,
            "lap_progress": lap_progress,
        }
        if variant == TRAFFIC_AWARE:
            ahead_speed = np.maximum(speed - 5.0 - 0.1 * clock, 0.0)
            series["distance_to_car_ahead"] = 20.0 + (index % 9) * 3.0 + 0.4 * clock
            series["car_ahead_speed"] = ahead_speed
            series["relative_speed"] = speed - ahead_speed
            series["car_ahead_throttle"] = np.clip(throttle - 5.0, 0.0, 100.0)
            series["car_ahead_brake"] = np.full(total_steps, 1.0 if index % 13 == 0 else 0.0)
            series["car_ahead_rpm"] = 6800.0 + ahead_speed * 25.0
            series["car_ahead_gear"] = np.clip(np.floor(1.0 + ahead_speed / 45.0), 1.0, 8.0)
            series["car_ahead_valid"] = np.ones(total_steps)
        inputs[index] = np.stack([series[name][:INPUT_STEPS] for name in channels], axis=-1)
        targets[index] = speed[INPUT_STEPS:]
    return SyntheticRamp(
        train_inputs=inputs[:n_train],
        train_targets=targets[:n_train],
        val_inputs=inputs[n_train:],
        val_targets=targets[n_train:],
        channels=channels,
        variant=variant,
        data="synthetic",
        circuit="synthetic",
    )


def _epoch_limit(max_epochs: int, smoke: bool) -> int:
    if isinstance(max_epochs, bool) or not isinstance(max_epochs, int) or max_epochs < 1:
        raise ValueError("max_epochs must be a positive int")
    if smoke:
        return min(max_epochs, SMOKE_MAX_EPOCHS)
    return max_epochs


def _check_partition(
    name: str,
    inputs: np.ndarray,
    targets: np.ndarray,
    n_channels: int,
) -> None:
    features = np.asarray(inputs)
    speeds = np.asarray(targets)
    if features.ndim != 3 or features.shape[1:] != (INPUT_STEPS, n_channels):
        raise ValueError(
            f"{name} inputs must have shape (rows, {INPUT_STEPS}, {n_channels})"
        )
    if speeds.shape != (features.shape[0], FORECAST_STEPS):
        raise ValueError(f"{name} targets must have shape (rows, {FORECAST_STEPS})")
    if features.shape[0] < 1:
        raise ValueError(f"{name} needs at least one row")
    if not np.isfinite(features).all() or not np.isfinite(speeds).all():
        raise ValueError(f"{name} contains NaN or infinite values")


def _clone_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def _training_mse(
    model: SpeedLSTM,
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    batch_size: int = 512,
) -> float:
    """Mean squared error in the scaled target space, with dropout off.

    The mean is over every target element. Batches keep a long race from
    building one activation for the whole partition.
    """

    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            stop = start + batch_size
            loss = nn.functional.mse_loss(
                model(features[start:stop]),
                targets[start:stop],
                reduction="sum",
            )
            if not torch.isfinite(loss):
                raise RuntimeError("training MSE is not finite")
            total += float(loss.item())
            count += int(targets[start:stop].numel())
    if count < 1:
        raise RuntimeError("training MSE has no target elements")
    return total / count


def _validation_mae_kmh(
    model: SpeedLSTM,
    features: torch.Tensor,
    targets_kmh: np.ndarray,
    target_scaler: SpeedScaler,
    *,
    batch_size: int = 512,
) -> float:
    """In-circuit validation MAE in km/h. This does not fit the scaler."""

    model.eval()
    absolute_error = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            stop = start + batch_size
            scaled = model(features[start:stop]).detach().cpu().numpy()
            predicted = target_scaler.inverse_transform(scaled)
            error = np.abs(predicted - targets_kmh[start:stop])
            absolute_error += float(error.sum())
            count += int(error.size)
    if count < 1:
        raise RuntimeError("validation MAE has no target elements")
    mae = absolute_error / count
    if not np.isfinite(mae):
        raise RuntimeError("validation MAE is not finite")
    return mae


def _run_epoch(
    model: SpeedLSTM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> None:
    model.train()
    for batch_inputs, batch_targets in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(batch_inputs), batch_targets)
        if not torch.isfinite(loss):
            raise RuntimeError("training loss is not finite")
        loss.backward()
        optimizer.step()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def format_run_log(record: dict) -> str:
    """One line per field that a smoke run has to show."""

    window = record["window"]
    lines = [
        f"data: {record['data']}",
        f"circuit: {record['circuit']}",
        f"source: {record.get('source', '')}",
        f"variant: {record['variant']}",
        f"channels: {','.join(record['channels'])}",
        (
            "window: "
            f"input_steps={window['input_steps']} "
            f"forecast_steps={window['forecast_steps']} "
            f"sample_rate_hz={window['sample_rate_hz']}"
        ),
        f"seed: {record['seed']}",
        f"epoch_count: {record['epoch_count']}",
        f"max_epochs: {record['max_epochs']}",
        f"smoke: {str(record['smoke']).lower()}",
        f"epoch_limit: {record['epoch_limit']}",
        f"learning_rate: {record['learning_rate']}",
        f"batch_size: {record['batch_size']}",
        f"patience: {record['patience']}",
        f"loss: {record['loss']}",
        f"optimizer: {record['optimizer']}",
        f"initialization: {record['initialization']}",
        f"model_definition_version: {record['model_definition_version']}",
        f"parameter_count: {record['parameter_count']}",
        f"traffic_parameter_count_difference: {record['traffic_parameter_count_difference']}",
        f"parameter_difference_note: {record['parameter_difference_note']}",
        f"train_mse_initial: {record['train_mse_initial']:.8f}",
    ]
    for epoch in record["epochs"]:
        lines.append(
            f"epoch {epoch['epoch']} train_mse={epoch['train_mse']:.8f} "
            f"val_mae_kmh={epoch['val_mae_kmh']:.8f}"
        )
    lines.extend(
        [
            f"saved_epoch: {record['saved_epoch']}",
            f"train_mse_final: {record['train_mse_final']:.8f}",
            f"best_validation_mae_kmh: {record['best_validation_mae_kmh']:.8f}",
            f"checkpoint: {record['checkpoint']}",
            f"checkpoint_label: {record['label']}",
        ]
    )
    if "test_seasons_loaded" in record:
        lines.append(f"test_seasons_loaded: {str(record['test_seasons_loaded']).lower()}")
    if "validation_persistence_mae_kmh" in record:
        lines.append(
            f"validation_persistence_mae_kmh: {record['validation_persistence_mae_kmh']:.8f}"
        )
    if "validation_linear_mae_kmh" in record:
        lines.append(
            f"validation_linear_mae_kmh: {record['validation_linear_mae_kmh']:.8f}"
        )
    if "driver_only_shared_window_validation_mae_kmh" in record:
        lines.append(
            "driver_only_shared_window_validation_mae_kmh: "
            f"{record['driver_only_shared_window_validation_mae_kmh']:.8f}"
        )
    if "windows_dropped_for_car_ahead_change" in record:
        lines.append(
            "windows_dropped_for_car_ahead_change: "
            f"{record['windows_dropped_for_car_ahead_change']}"
        )
    return "\n".join(lines)


def train_speed_model(
    train_inputs: np.ndarray,
    train_targets: np.ndarray,
    val_inputs: np.ndarray,
    val_targets: np.ndarray,
    *,
    variant: str = DRIVER_ONLY,
    seed: int = 0,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_PATIENCE,
    checkpoint_path: Path,
    circuit: str = "synthetic",
    synthetic: bool = True,
    smoke: bool = False,
    record_extra: dict | None = None,
) -> TrainResult:
    """Fit scalers on the training rows, then train from scratch.

    ``val_inputs`` and ``val_targets`` are the in-circuit validation
    partition. They are scored for early stopping and are not used to
    compute scaler mean or scale. Targets are speeds in km/h. The loss
    is MSE on those speeds after the training-set scaler is applied.

    The returned checkpoint is the epoch with the lowest validation MAE.
    Early stopping ends the run after ``patience`` epochs that did not
    improve that MAE. A smoke run still uses the default budget as its
    configured maximum and then caps the epochs actually run at 2.
    """

    if smoke and not synthetic:
        raise ValueError("a smoke run uses synthetic data and must be labeled synthetic")
    if not isinstance(circuit, str) or not circuit:
        raise ValueError("circuit must be a non-empty string")
    if not learning_rate > 0:
        raise ValueError("learning_rate must be positive")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive int")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 1:
        raise ValueError("patience must be a positive int")
    channels = channels_for_variant(variant)
    _check_partition("train", train_inputs, train_targets, len(channels))
    _check_partition("val", val_inputs, val_targets, len(channels))
    limit = _epoch_limit(max_epochs, smoke)
    started = time.perf_counter()

    # Training rows only. The validation partition is transformed later
    # and is not an argument to either fit.
    input_scaler = ChannelScaler.fit(train_inputs)
    target_scaler = SpeedScaler.fit(train_targets)
    if input_scaler.n_rows != len(train_inputs) or target_scaler.n_rows != len(train_targets):
        raise RuntimeError("scaler row count does not match the training partition")

    counts = parameter_count_report(seed=seed)
    model = build_speed_lstm(variant, seed=seed)
    train_x = torch.tensor(input_scaler.transform(train_inputs), dtype=torch.float32)
    train_y = torch.tensor(target_scaler.transform(train_targets), dtype=torch.float32)
    val_x = torch.tensor(input_scaler.transform(val_inputs), dtype=torch.float32)
    val_targets_kmh = np.asarray(val_targets, dtype=np.float64)

    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    initial_mse = _training_mse(model, train_x, train_y)
    best_mae = float("inf")
    best_epoch = 0
    best_state = _clone_state(model)
    stall = 0
    epoch_rows: list[dict] = []
    for epoch in range(1, limit + 1):
        _run_epoch(model, loader, optimizer)
        train_mse = _training_mse(model, train_x, train_y)
        val_mae = _validation_mae_kmh(model, val_x, val_targets_kmh, target_scaler)
        epoch_rows.append(
            {"epoch": epoch, "train_mse": train_mse, "val_mae_kmh": val_mae}
        )
        print(
            f"epoch {epoch} train_mse={train_mse:.8f} val_mae_kmh={val_mae:.8f}",
            flush=True,
        )
        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            best_state = _clone_state(model)
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                break

    model.load_state_dict(best_state)
    final_mse = _training_mse(model, train_x, train_y)
    training_seconds = time.perf_counter() - started
    label = "synthetic" if synthetic else "recorded"
    checkpoint_path = Path(checkpoint_path)
    try:
        displayed_checkpoint = str(checkpoint_path.resolve().relative_to(ROOT))
    except ValueError:
        displayed_checkpoint = str(checkpoint_path)
    record = {
        "data": label,
        "label": label,
        "circuit": circuit,
        "variant": variant,
        "channels": list(channels),
        "window": {
            "input_steps": INPUT_STEPS,
            "forecast_steps": FORECAST_STEPS,
            "sample_rate_hz": SAMPLE_RATE_HZ,
        },
        "seed": seed,
        "epoch_count": len(epoch_rows),
        "max_epochs": max_epochs,
        "smoke": bool(smoke),
        "epoch_limit": limit,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "patience": patience,
        "loss": "mse",
        "optimizer": "adam",
        "initialization": "from_scratch",
        "early_stopping": "in_circuit_validation_mae",
        "model_definition_version": MODEL_DEFINITION_VERSION,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "parameter_count": counts["traffic_aware"] if variant == TRAFFIC_AWARE else counts["driver_only"],
        "traffic_parameter_count_difference": counts["difference"],
        "parameter_difference_note": counts["note"],
        "train_mse_initial": initial_mse,
        "train_mse_final": final_mse,
        "saved_epoch": best_epoch,
        "best_validation_mae_kmh": best_mae,
        "epochs": epoch_rows,
        "checkpoint": displayed_checkpoint,
        "training_seconds": training_seconds,
        "run_environment": run_environment(),
    }
    if synthetic:
        record["data"] = "synthetic"
        record["label"] = "synthetic"
        record["source"] = "synthetic ramp"
    if record_extra:
        overlap = set(record_extra) & set(record)
        if overlap:
            raise ValueError(f"record_extra repeats {sorted(overlap)}")
        record.update(record_extra)
    forecaster = Forecaster(
        model=model,
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        feature_order=channels,
        variant=variant,
        model_definition_version=MODEL_DEFINITION_VERSION,
        synthetic=synthetic,
        circuit=circuit,
        data=label,
    )
    save_checkpoint(checkpoint_path, forecaster, record)
    if smoke or not synthetic:
        sidecar = checkpoint_path.with_suffix(".json")
        sidecar.write_text(json.dumps(_jsonable(record), indent=2) + "\n", encoding="utf-8")
    log = format_run_log(record)
    print(log)
    return TrainResult(
        checkpoint_path=checkpoint_path,
        forecaster=forecaster,
        config=record,
        train_mse_initial=initial_mse,
        train_mse_final=final_mse,
        best_validation_mae_kmh=best_mae,
        epochs_completed=len(epoch_rows),
        log=log,
    )


def synthetic_smoke_laps(variant: str = DRIVER_ONLY, seed: int = 0) -> pd.DataFrame:
    """Construct a 4 Hz lap table for ``--smoke``. Not a FastF1 session.

    Two training laps and one validation lap. Each lap lasts 40 seconds
    including both endpoints, which is 161 samples. The window builder
    keeps 29 windows per lap: cutoffs at 9.75s, 10.75s, ..., 37.75s.
    Training uses weekend ``synthetic-train`` (58 windows). Validation
    uses weekend ``synthetic-val`` (29 windows). Partitions are whole
    weekends, assigned before the windows are cut.
    """

    if variant not in {DRIVER_ONLY, TRAFFIC_AWARE}:
        raise ValueError(f"unknown variant {variant!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    frames = [
        _smoke_lap("synthetic-train", lap=1, speed_base=100.0 + seed, variant=variant),
        _smoke_lap("synthetic-train", lap=2, speed_base=190.0 + seed, variant=variant),
        _smoke_lap("synthetic-val", lap=1, speed_base=300.0 + seed, variant=variant),
    ]
    return pd.concat(frames, ignore_index=True)


def _smoke_lap(weekend: str, lap: int, speed_base: float, variant: str) -> pd.DataFrame:
    """One regular ramp lap. Speed steps by 0.5 km/h per 4 Hz sample."""

    n_samples = 40 * SAMPLE_RATE_HZ + 1
    step = np.arange(n_samples, dtype=np.float64)
    time = step / SAMPLE_RATE_HZ
    speed = speed_base + 0.5 * step
    frame = {
        "weekend": weekend,
        "session": "synthetic",
        "driver": "SYN",
        "lap": lap,
        "time": time,
        "speed": speed,
        "throttle": np.full(n_samples, 70.0),
        "brake": np.zeros(n_samples),
        "rpm": 7000.0 + speed,
        "gear": np.full(n_samples, 5.0),
        "lap_progress": time / 40.0,
    }
    if variant == TRAFFIC_AWARE:
        frame["gap_m"] = np.full(n_samples, 25.0)
        frame["ahead_speed"] = speed - 5.0
        frame["relative_speed"] = np.full(n_samples, 5.0)
        frame["ahead_throttle"] = np.full(n_samples, 55.0)
        frame["ahead_brake"] = np.zeros(n_samples)
        frame["ahead_rpm"] = 6400.0 + frame["ahead_speed"]
        frame["ahead_gear"] = np.full(n_samples, 4.0)
        frame["ahead_valid"] = np.ones(n_samples)
        frame["ahead_id"] = "SYN"
    return pd.DataFrame(frame)


def _smoke_checkpoint(variant: str) -> Path:
    if variant not in {DRIVER_ONLY, TRAFFIC_AWARE}:
        raise ValueError(f"unknown variant {variant!r}")
    return ROOT / "checkpoints" / f"smoke_synthetic_{variant}.pt"


def _git_state() -> dict:
    """Commit and dirty flag for the run record. Empty when git is unavailable."""

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "", "git_dirty": True}
    state = {"git_commit": commit, "git_dirty": bool(dirty)}
    if dirty:
        # A dirty tree is not reproducible from the commit alone. The hash
        # lets a later reader check whether their working diff matches.
        try:
            diff = subprocess.check_output(
                ["git", "diff", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
            )
        except (OSError, subprocess.CalledProcessError):
            diff = b""
        state["git_diff_sha256"] = hashlib.sha256(diff).hexdigest()
        try:
            untracked = subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).split()
        except (OSError, subprocess.CalledProcessError):
            untracked = []
        state["git_untracked"] = sorted(untracked)
        # git diff skips new files, so hash the content of new code and
        # config files too. Result tables and plots are left out.
        code = hashlib.sha256()
        for name in sorted(untracked):
            if name.endswith((".py", ".yaml", ".yml", ".txt", ".ini")):
                code.update(name.encode("utf-8") + b"\0")
                code.update((ROOT / name).read_bytes())
        state["git_untracked_code_sha256"] = code.hexdigest()
    return state


def write_source_snapshot(path: Path) -> None:
    """Save the uncommitted source a dirty run used, as a small tar.gz.

    It holds the base commit, ``git diff HEAD`` byte for byte (its sha256
    is ``git_diff_sha256``) and every new code or config file under
    ``untracked/`` (they give ``git_untracked_code_sha256``). Later edits
    to the working tree then cannot orphan the run record.
    """

    diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=ROOT)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, text=True
    ).split()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tar:

        def add(name: str, data: bytes) -> None:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            tar.addfile(info, io.BytesIO(data))

        add("base_commit.txt", commit)
        add("git_diff_HEAD.patch", diff)
        for name in sorted(untracked):
            if name.endswith((".py", ".yaml", ".yml", ".txt", ".ini")):
                add("untracked/" + name, (ROOT / name).read_bytes())


def _package_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001 - a missing package is recorded, not fatal
        return "not installed"


def _cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def run_environment() -> dict:
    """Library versions and hardware for the run record.

    Training runs on the CPU: no tensor is moved to an accelerator, so the
    device is recorded as cpu even when MPS or CUDA is present.
    """

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "fastf1": _package_version("fastf1"),
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "cpu_count": os.cpu_count(),
        "torch_threads": torch.get_num_threads(),
        "device": "cpu",
    }


def _water_fill(sizes: dict, quota: int) -> dict:
    """Split ``quota`` as evenly as possible across groups of ``sizes``.

    A group smaller than its even share keeps every row, and the rest is
    shared among the larger groups. Leftover single rows go to groups in
    sorted key order, so the result is deterministic.
    """

    remaining = dict(sizes)
    allocation = {key: 0 for key in sizes}
    left = int(quota)
    while left > 0 and remaining:
        share = left // len(remaining)
        small = {key: size for key, size in remaining.items() if size <= share}
        if small:
            for key, size in small.items():
                allocation[key] += size
                left -= size
                del remaining[key]
            continue
        for key in remaining:
            allocation[key] += share
        left -= share * len(remaining)
        for key in sorted(remaining)[:left]:
            allocation[key] += 1
        left = 0
    return allocation


def select_training_windows(
    example_ids,
    cap: int,
    *,
    selection_seed: int = TRAIN_WINDOW_SELECTION_SEED,
) -> np.ndarray:
    """Indices of at most ``cap`` training windows, balanced by weekend then driver.

    The cap is split evenly across weekends, then each weekend's share is
    split evenly across its drivers (``_water_fill``). Inside one
    weekend-driver group the windows are drawn uniformly at random with
    ``selection_seed``. The returned indices are sorted.
    """

    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise ValueError("cap must be a positive int")
    groups: dict[str, dict[str, list[int]]] = {}
    for index, example in enumerate(example_ids):
        groups.setdefault(example.weekend, {}).setdefault(example.driver, []).append(index)
    total = sum(len(rows) for drivers in groups.values() for rows in drivers.values())
    if total <= cap:
        return np.arange(total, dtype=int)
    rng = np.random.default_rng(selection_seed)
    weekend_quota = _water_fill(
        {weekend: sum(len(rows) for rows in drivers.values()) for weekend, drivers in groups.items()},
        cap,
    )
    chosen: list[int] = []
    for weekend in sorted(groups):
        drivers = groups[weekend]
        driver_quota = _water_fill(
            {driver: len(rows) for driver, rows in drivers.items()},
            weekend_quota[weekend],
        )
        for driver in sorted(drivers):
            rows = np.asarray(drivers[driver], dtype=int)
            take = driver_quota[driver]
            if take >= rows.size:
                chosen.extend(rows.tolist())
            else:
                chosen.extend(rng.choice(rows, size=take, replace=False).tolist())
    return np.asarray(sorted(chosen), dtype=int)


def _write_window_selection(path: Path, example_ids) -> str:
    """Write the kept training-window ids as gzipped CSV; return their sha256."""

    lines = ["weekend,session,driver,lap,cutoff_time"]
    lines.extend(
        f"{e.weekend},{e.session},{e.driver},{e.lap},{float(e.cutoff_time):.3f}"
        for e in example_ids
    )
    body = ("\n".join(lines) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as handle:
        handle.write(body)
    return hashlib.sha256(body).hexdigest()


def _validation_horizon_report(
    forecaster: Forecaster,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int = 1024,
) -> dict:
    """Model, persistence and linear MAE at 0.5 s, 1 s, 2 s and over all 8 steps."""

    features = np.asarray(inputs)
    actual = np.asarray(targets, dtype=np.float64)
    predicted = np.concatenate(
        [forecaster.predict(features[start:start + batch_size]) for start in range(0, len(features), batch_size)]
    ).reshape(actual.shape)
    history = np.asarray(features[:, :, 0], dtype=np.float64)
    forecasts = {
        "model": predicted,
        "persistence": persistence_forecast(history[:, -1], FORECAST_STEPS),
        "linear": linear_extrapolation_forecast(
            history, FORECAST_STEPS, sample_rate_hz=SAMPLE_RATE_HZ, lookback_seconds=1.0
        ),
    }
    report: dict = {}
    for name, forecast in forecasts.items():
        error = np.abs(forecast - actual)
        row = {"all": float(error.mean())}
        for seconds in POINT_HORIZONS_S:
            step = _horizon_index(seconds, FORECAST_STEPS, SAMPLE_RATE_HZ)
            row[f"{seconds:g}s"] = float(error[:, step].mean())
        report[name] = row
    return report


def _validation_baselines(inputs: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    """Persistence and linear-extrapolation MAE on the validation windows, in km/h."""

    history = np.asarray(inputs[:, :, 0], dtype=np.float64)
    actual = np.asarray(targets, dtype=np.float64)
    persistence = persistence_forecast(history[:, -1], FORECAST_STEPS)
    linear = linear_extrapolation_forecast(
        history,
        FORECAST_STEPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        lookback_seconds=1.0,
    )
    return {
        "validation_persistence_mae_kmh": float(np.mean(np.abs(persistence - actual))),
        "validation_linear_mae_kmh": float(np.mean(np.abs(linear - actual))),
    }


def _recorded_checkpoint(circuit: str, variant: str, seed: int) -> Path:
    return ROOT / "checkpoints" / f"{circuit.lower()}_{variant}_seed{seed}.pt"


def driver_only_inputs(inputs: np.ndarray, channels: tuple[str, ...]) -> np.ndarray:
    """Leading driver-only channels from a traffic-aware window tensor.

    The paired comparison scores the saved driver-only model on these
    channels of the windows the traffic rules kept. It does not build a
    second window set.
    """

    width = len(DRIVER_ONLY_CHANNELS)
    if tuple(channels[:width]) != DRIVER_ONLY_CHANNELS:
        raise ValueError("driver-only channels are not the leading channels")
    features = np.asarray(inputs)
    if features.ndim != 3 or features.shape[-1] != len(channels):
        raise ValueError("inputs do not match the channel list")
    return features[:, :, :width]


def _forecaster_mae_kmh(
    forecaster: Forecaster,
    inputs: np.ndarray,
    targets: np.ndarray,
    *,
    batch_size: int = 512,
) -> float:
    """MAE in km/h using the checkpoint's saved scalers. Nothing is refit."""

    features = np.asarray(inputs)
    actual = np.asarray(targets, dtype=np.float64)
    absolute_error = 0.0
    count = 0
    for start in range(0, features.shape[0], batch_size):
        stop = start + batch_size
        predicted = forecaster.predict(features[start:stop])
        error = np.abs(predicted - actual[start:stop])
        absolute_error += float(error.sum())
        count += int(error.size)
    if count < 1:
        raise RuntimeError("shared-window MAE has no target elements")
    mae = absolute_error / count
    if not np.isfinite(mae):
        raise RuntimeError("shared-window MAE is not finite")
    return mae


def _driver_only_history(circuit: str, seed: int) -> dict:
    """Saved driver-only run record, if one was written. Not a new training run."""

    summary_path = (
        ROOT / "results" / circuit.lower() / f"{DRIVER_ONLY}_seed{seed}_validation.json"
    )
    if summary_path.is_file():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    checkpoint = _recorded_checkpoint(circuit, DRIVER_ONLY, seed)
    if not checkpoint.is_file():
        return {}
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu")
    record = payload.get("record") if isinstance(payload, dict) else None
    return record if isinstance(record, dict) else {}


def _score_saved_driver_only(
    circuit: str,
    seed: int,
    inputs: np.ndarray,
    targets: np.ndarray,
) -> dict:
    """Score the existing driver-only checkpoint. Do not train another one."""

    path = _recorded_checkpoint(circuit, DRIVER_ONLY, seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing driver-only checkpoint {path}. "
            "Refusing to start another driver-only training run."
        )
    forecaster = load_forecaster(path)
    if forecaster.variant != DRIVER_ONLY or forecaster.synthetic or forecaster.circuit != circuit:
        raise RuntimeError(
            f"{path} is not the recorded {circuit} driver-only checkpoint"
        )
    mae = _forecaster_mae_kmh(forecaster, inputs, targets)
    history = _driver_only_history(circuit, seed)
    try:
        displayed = str(path.resolve().relative_to(ROOT))
    except ValueError:
        displayed = str(path)
    scored = {
        "driver_only_checkpoint": displayed,
        "driver_only_retrained": False,
        "driver_only_shared_window_validation_mae_kmh": mae,
        "paired_comparison": (
            "Both models are scored on the windows kept after the traffic "
            "rules. A window is dropped when the car ahead changes inside "
            "the 10 s input while ahead_valid is 1. The driver-only model "
            "was not retrained. It was trained on the larger driver-only "
            "window set, which had no traffic columns and did not apply "
            "that filter. Clear air stays in the kept set with ahead_valid "
            "0 and the traffic channels set to 0."
        ),
    }
    trained_rows = history.get("window_train_rows")
    original_val_rows = history.get("window_val_rows")
    original_mae = history.get("best_validation_mae_kmh")
    if trained_rows is not None:
        scored["driver_only_trained_window_rows"] = int(trained_rows)
    if original_val_rows is not None:
        scored["driver_only_original_validation_windows"] = int(original_val_rows)
    if original_mae is not None:
        scored["driver_only_original_validation_mae_kmh"] = float(original_mae)
    return scored


def _run_smoke(args) -> int:
    checkpoint = args.checkpoint or _smoke_checkpoint(args.variant)
    built = build_windows(synthetic_smoke_laps(args.variant, seed=args.seed))
    train_index = np.array(
        [i for i, example in enumerate(built.example_ids) if example.weekend == "synthetic-train"],
        dtype=int,
    )
    val_index = np.array(
        [i for i, example in enumerate(built.example_ids) if example.weekend == "synthetic-val"],
        dtype=int,
    )
    print("window_source: synthetic lap table")
    print("fastf1_session_loaded: false")
    print(
        "window_rejections: "
        + " ".join(f"{name}={count}" for name, count in built.rejections.items())
    )
    print(f"window_train_rows: {train_index.size}")
    print(f"window_val_rows: {val_index.size}")
    print(f"window_channels: {','.join(built.channels)}")
    if built.channels != channels_for_variant(args.variant):
        print("window channels do not match the requested variant", file=sys.stderr)
        return 1
    if train_index.size < 1 or val_index.size < 1:
        print("synthetic window build produced an empty partition", file=sys.stderr)
        return 1
    result = train_speed_model(
        built.inputs[train_index],
        built.targets[train_index],
        built.inputs[val_index],
        built.targets[val_index],
        variant=args.variant,
        seed=args.seed,
        checkpoint_path=checkpoint,
        circuit="synthetic",
        synthetic=True,
        smoke=True,
    )
    reloaded = load_forecaster(result.checkpoint_path)
    speeds = reloaded.predict(built.inputs[train_index[0]])
    if speeds.shape != (FORECAST_STEPS,) or not np.isfinite(speeds).all():
        print("reloaded predict did not return 8 finite km/h speeds", file=sys.stderr)
        return 1
    if not reloaded.synthetic or reloaded.data != "synthetic":
        print("reloaded checkpoint is not labeled synthetic", file=sys.stderr)
        return 1
    print(f"reloaded_predict_shape: {tuple(speeds.shape)}")
    print(f"reloaded_predict_units: {reloaded.target_scaler.units}")
    print(
        "reloaded_predict_kmh: "
        + np.array2string(speeds, precision=4, separator=", ")
    )
    return 0


def _run_recorded(args) -> int:
    """Train on cached train seasons and score the validation season only."""

    if args.variant not in {DRIVER_ONLY, TRAFFIC_AWARE}:
        print(f"unknown variant {args.variant}", file=sys.stderr)
        return 2
    pipeline_started = time.perf_counter()
    train_years, val_years = training_seasons()
    table, info = load_training_lap_table(
        args.circuit,
        traffic=args.variant == TRAFFIC_AWARE,
    )
    print(f"building windows from {len(table)} telemetry rows", flush=True)
    built = build_windows(table)
    if built.channels != channels_for_variant(args.variant):
        print("window channels do not match the requested variant", file=sys.stderr)
        return 1
    train_weekends = {weekend_id(year, args.circuit) for year in train_years}
    val_weekends = {weekend_id(year, args.circuit) for year in val_years}
    train_index = []
    val_index = []
    for index, example in enumerate(built.example_ids):
        if example.weekend in train_weekends:
            train_index.append(index)
        elif example.weekend in val_weekends:
            val_index.append(index)
        else:
            print(
                f"window weekend {example.weekend} is not a train or validation weekend",
                file=sys.stderr,
            )
            return 1
    train_index = np.asarray(train_index, dtype=int)
    val_index = np.asarray(val_index, dtype=int)
    train_windows_available = int(train_index.size)
    selection: dict = {}
    if args.max_train_windows is not None:
        keep = select_training_windows(
            [built.example_ids[i] for i in train_index], args.max_train_windows
        )
        train_index = train_index[keep]
        kept_ids = [built.example_ids[i] for i in train_index]
        ids_path = ROOT / "results" / args.circuit.lower() / (
            f"{args.circuit.lower()}_{args.variant}_train_windows.csv.gz"
        )
        per_weekend: dict[str, int] = {}
        for example in kept_ids:
            per_weekend[example.weekend] = per_weekend.get(example.weekend, 0) + 1
        selection = {
            "train_window_cap": int(args.max_train_windows),
            "train_windows_available": train_windows_available,
            "train_window_selection": {
                "method": "even split across weekends, then across drivers in each weekend; uniform random inside each weekend-driver group",
                "selection_seed": TRAIN_WINDOW_SELECTION_SEED,
                "independent_of_training_seed": True,
                "per_weekend": per_weekend,
                "drivers": len({(e.weekend, e.driver) for e in kept_ids}),
                "ids_file": str(ids_path.relative_to(ROOT)),
                "ids_sha256": _write_window_selection(ids_path, kept_ids),
            },
        }
        print(
            f"train_window_cap: {args.max_train_windows} "
            f"(kept {train_index.size} of {train_windows_available})"
        )
    print("window_source: FastF1")
    print("fastf1_session_loaded: true")
    print("test_seasons_loaded: false")
    print(f"train_seasons: {' '.join(str(year) for year in train_years)}")
    print(f"val_seasons: {' '.join(str(year) for year in val_years)}")
    print(
        "window_rejections: "
        + " ".join(f"{name}={count}" for name, count in built.rejections.items())
    )
    print(f"window_train_rows: {train_index.size}")
    print(f"window_val_rows: {val_index.size}")
    print(f"window_channels: {','.join(built.channels)}")
    if train_index.size < 1 or val_index.size < 1:
        print("recorded window build produced an empty partition", file=sys.stderr)
        return 1
    train_inputs = built.inputs[train_index]
    train_targets = built.targets[train_index]
    val_inputs = built.inputs[val_index]
    val_targets = built.targets[val_index]
    baselines = _validation_baselines(val_inputs, val_targets)
    comparison: dict = {}
    if args.variant == TRAFFIC_AWARE:
        print(
            "scoring saved driver-only checkpoint on the shared validation windows",
            flush=True,
        )
        try:
            comparison = _score_saved_driver_only(
                args.circuit,
                args.seed,
                driver_only_inputs(val_inputs, built.channels),
                val_targets,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        valid_flag = val_inputs[:, :, -1]
        comparison["validation_ahead_valid_step_fraction"] = float(np.mean(valid_flag))
        comparison["train_ahead_valid_step_fraction"] = float(np.mean(train_inputs[:, :, -1]))
        comparison["windows_dropped_for_car_ahead_change"] = int(
            built.rejections["traffic_identity"]
        )
        for key in ("traffic", "ahead_identity", "fastf1_version", "ahead_valid_fraction"):
            if key in info:
                comparison[key] = info[key]
        print(
            "driver_only_shared_window_validation_mae_kmh: "
            f"{comparison['driver_only_shared_window_validation_mae_kmh']:.8f}",
            flush=True,
        )
        print(
            "windows_dropped_for_car_ahead_change: "
            f"{comparison['windows_dropped_for_car_ahead_change']}",
            flush=True,
        )
    checkpoint = args.checkpoint or _recorded_checkpoint(args.circuit, args.variant, args.seed)
    if not selection:
        selection = {"train_window_cap": None, "train_windows_available": train_windows_available}
    git_state = _git_state()
    if git_state["git_dirty"] and git_state["git_commit"]:
        snapshot = ROOT / "results" / args.circuit.lower() / (
            f"{args.variant}_seed{args.seed}_source_snapshot.tar.gz"
        )
        write_source_snapshot(snapshot)
        git_state["source_snapshot"] = str(snapshot.relative_to(ROOT))
        print(f"uncommitted source saved to {git_state['source_snapshot']}", flush=True)
    result = train_speed_model(
        train_inputs,
        train_targets,
        val_inputs,
        val_targets,
        variant=args.variant,
        seed=args.seed,
        max_epochs=args.max_epochs,
        checkpoint_path=checkpoint,
        circuit=args.circuit,
        synthetic=False,
        smoke=False,
        record_extra={
            "source": info["source"],
            "train_seasons": info["train_seasons"],
            "val_seasons": info["val_seasons"],
            "test_seasons_loaded": info["test_seasons_loaded"],
            "track_length_m": info["track_length_m"],
            "lap_progress": info["lap_progress"],
            "filters": info["filters"],
            "skipped_drivers": info["skipped_drivers"],
            **baselines,
            **comparison,
            **git_state,
            "window_rejections": built.rejections,
            "window_train_rows": int(train_index.size),
            "window_val_rows": int(val_index.size),
            **selection,
            "test_scored": False,
        },
    )
    improvement = baselines["validation_persistence_mae_kmh"] - result.best_validation_mae_kmh
    summary = dict(result.config)
    summary["validation_improvement_vs_persistence_kmh"] = improvement
    summary["validation_mae_by_horizon_kmh"] = _validation_horizon_report(
        result.forecaster, val_inputs, val_targets
    )
    summary["beats_persistence"] = bool(improvement > 0.0)
    summary["beats_linear"] = bool(
        result.best_validation_mae_kmh < baselines["validation_linear_mae_kmh"]
    )
    summary["pipeline_seconds"] = time.perf_counter() - pipeline_started
    if args.variant == TRAFFIC_AWARE:
        driver_mae = comparison["driver_only_shared_window_validation_mae_kmh"]
        versus_driver = driver_mae - result.best_validation_mae_kmh
        summary["validation_improvement_vs_driver_only_kmh"] = versus_driver
        summary["traffic_helped"] = bool(versus_driver > 0.0)
        print(f"validation_improvement_vs_driver_only_kmh: {versus_driver:.8f}")
        print(f"traffic_helped: {str(summary['traffic_helped']).lower()}")
    summary_path = (
        ROOT / "results" / args.circuit.lower() / f"{args.variant}_seed{args.seed}_validation.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    sidecar = result.checkpoint_path.with_suffix(".json")
    sidecar.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    print(f"validation_improvement_vs_persistence_kmh: {improvement:.8f}")
    print(f"summary: {summary_path.relative_to(ROOT)}")
    print("test_scored: false")
    reloaded = load_forecaster(result.checkpoint_path)
    if reloaded.synthetic or reloaded.data != "recorded" or reloaded.circuit != args.circuit:
        print("reloaded checkpoint is not the recorded circuit run", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Command-line parser. Parsing does not load a session or train."""

    parser = argparse.ArgumentParser(description="Train the stage A speed LSTM.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Cap training at 2 epochs on windows from a synthetic lap table. "
            "The configured maximum stays 50. Artifacts are labeled synthetic. "
            "No FastF1 session is loaded."
        ),
    )
    parser.add_argument(
        "--circuit",
        choices=CANONICAL_CIRCUITS,
        help=(
            "Train on this circuit's cached train seasons and select the "
            "checkpoint with the validation season. driver-only omits the "
            "car ahead. traffic-aware loads it and scores the saved "
            "driver-only checkpoint on the same kept windows. "
            "The test season is not loaded."
        ),
    )
    parser.add_argument(
        "--variant",
        choices=(DRIVER_ONLY, TRAFFIC_AWARE),
        default=DRIVER_ONLY,
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--max-train-windows",
        type=int,
        default=None,
        help=(
            "Cap the training windows at this count, balanced across weekends "
            "and drivers. The selection uses a fixed seed, independent of "
            "--seed, and is written under results/<circuit>/. Validation is "
            "never capped."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train on a synthetic lap table, or on cached train and validation races."""

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.smoke and args.circuit:
        parser.error("pass either --smoke or --circuit")
    if args.smoke:
        return _run_smoke(args)
    if args.circuit:
        return _run_recorded(args)
    parser.error("pass --smoke or --circuit")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
