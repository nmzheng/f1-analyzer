"""Stage A speed LSTM. Weights are initialized from scratch.

Two stacked LSTM layers, hidden size 64, dropout 0.1 between the layers.
The top layer's last hidden state goes to a linear head that emits all 8
future speeds at once, in the scaled target space.

Driver-only channels, in this order, shape ``(batch, 40, 6)`` at 4 Hz:

- speed, throttle, brake (0/1), rpm, gear, lap_progress

The traffic-aware model uses that same backbone and the same hidden size.
It keeps every driver-only channel and appends:

- distance_to_car_ahead, car_ahead_speed, relative_speed,
  car_ahead_throttle, car_ahead_brake, car_ahead_rpm, car_ahead_gear,
  car_ahead_valid

Those extra channels are not dropped. They change the first LSTM layer's
input-to-hidden matrix only: 4 gates * hidden size 64 * 8 extra channels
= 2048 parameters. The second layer, the biases, the recurrent weights,
and the 8-speed head stay the same size.

``SpeedLSTM.forward`` returns the 8 speeds in the scaled target space.
``Forecaster.predict`` inverse-scales them to km/h with the scaler that
was fit on the training partition only. Checkpoints store that scaler,
the feature order, and ``MODEL_DEFINITION_VERSION``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

MODEL_DEFINITION_VERSION = "stage-a-speed-lstm-v1"

SAMPLE_RATE_HZ = 4
INPUT_STEPS = 40
FORECAST_STEPS = 8
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.1

DRIVER_ONLY_CHANNELS = (
    "speed",
    "throttle",
    "brake",
    "rpm",
    "gear",
    "lap_progress",
)

# Appended after the driver-only channels. Same order as
# configs/silverstone.yaml. car_ahead_valid is 0 when the car physically
# ahead is unknown. A 0 distance with that flag unset is not a real gap.
TRAFFIC_EXTRA_CHANNELS = (
    "distance_to_car_ahead",
    "car_ahead_speed",
    "relative_speed",
    "car_ahead_throttle",
    "car_ahead_brake",
    "car_ahead_rpm",
    "car_ahead_gear",
    "car_ahead_valid",
)

TRAFFIC_AWARE_CHANNELS = DRIVER_ONLY_CHANNELS + TRAFFIC_EXTRA_CHANNELS

DRIVER_ONLY = "driver-only"
TRAFFIC_AWARE = "traffic-aware"

# Population std below this is treated as a constant channel. Scale 1
# keeps the transform finite without inventing variance.
_MIN_SCALE = 1e-8

PARAMETER_DIFFERENCE_NOTE = (
    "The traffic-aware model keeps every driver-only channel and adds "
    f"{len(TRAFFIC_EXTRA_CHANNELS)} car-ahead channels. Those extra inputs "
    "change only the first LSTM layer's input-to-hidden matrix: "
    f"4 gates * hidden size {HIDDEN_SIZE} * {len(TRAFFIC_EXTRA_CHANNELS)} "
    "extra channels = "
    f"{4 * HIDDEN_SIZE * len(TRAFFIC_EXTRA_CHANNELS)} parameters. "
    "The second layer, the biases, the recurrent weights, and the 8-speed "
    "head stay the same size. No extra channel is dropped."
)


def seed_run(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch so a run starts from a fixed state."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an int")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def channels_for_variant(variant: str) -> tuple[str, ...]:
    """Return the feature order for a model variant.

    Traffic-aware is the driver-only order plus every extra channel.
    """

    if variant == DRIVER_ONLY:
        return DRIVER_ONLY_CHANNELS
    if variant == TRAFFIC_AWARE:
        return TRAFFIC_AWARE_CHANNELS
    raise ValueError(
        f"unknown variant {variant!r}; expected {DRIVER_ONLY!r} or {TRAFFIC_AWARE!r}"
    )


def variant_for_channels(channels: Sequence[str]) -> str:
    """Match a feature order to a variant, or reject a partial order."""

    got = tuple(channels)
    if got == DRIVER_ONLY_CHANNELS:
        return DRIVER_ONLY
    if got == TRAFFIC_AWARE_CHANNELS:
        return TRAFFIC_AWARE
    raise ValueError(
        "feature order must be the driver-only channels, or those channels "
        "plus every traffic channel, in the documented order. Extra channels "
        f"are not dropped. Got {list(got)}."
    )


class SpeedLSTM(nn.Module):
    """Two-layer LSTM that predicts 8 future speeds in scaled space.

    ``forward`` expects ``(batch, 40, n_channels)`` and returns
    ``(batch, 8)``. The 8 values are in the training-set scaled speed
    space, not km/h. Use :meth:`Forecaster.predict` for km/h.
    """

    def __init__(
        self,
        n_channels: int,
        *,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        forecast_steps: int = FORECAST_STEPS,
    ) -> None:
        super().__init__()
        if n_channels < 1:
            raise ValueError("n_channels must be positive")
        if num_layers < 2:
            raise ValueError("dropout between layers needs at least two LSTM layers")
        if hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if forecast_steps < 1:
            raise ValueError("forecast_steps must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.n_channels = int(n_channels)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)
        self.forecast_steps = int(forecast_steps)
        # nn.LSTM applies dropout to every layer except the last, which is
        # the dropout between the two recurrent layers.
        self.lstm = nn.LSTM(
            input_size=self.n_channels,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout_p,
            batch_first=True,
        )
        self.head = nn.Linear(self.hidden_size, self.forecast_steps)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError("expected inputs with shape (batch, time, channels)")
        if inputs.shape[1] != INPUT_STEPS or inputs.shape[2] != self.n_channels:
            raise ValueError(
                f"expected shape (batch, {INPUT_STEPS}, {self.n_channels}), "
                f"got {tuple(inputs.shape)}. Extra channels are not dropped."
            )
        _sequence, (hidden, _cell) = self.lstm(inputs)
        # hidden is (num_layers, batch, hidden_size). The last index is the
        # top layer's state after the final input step.
        last = hidden[-1]
        return self.head(last)


def build_speed_lstm(variant: str, *, seed: int) -> SpeedLSTM:
    """Construct a stage A LSTM from scratch under ``seed``.

    Calling this twice with the same variant and seed rebuilds the same
    initial weights. It does not load a checkpoint.
    """

    channels = channels_for_variant(variant)
    seed_run(seed)
    return SpeedLSTM(n_channels=len(channels))


def count_parameters(model: nn.Module) -> int:
    """Count parameters in ``model``."""

    return sum(parameter.numel() for parameter in model.parameters())


def parameter_count_report(seed: int = 0) -> dict[str, int | str]:
    """Measure both variants and check the extra-input parameter formula.

    The measured difference has to equal ``4 * hidden_size * extra_channels``.
    That is the first layer's input-to-hidden growth. A mismatch means the
    module is not the architecture this version documents.
    """

    driver = build_speed_lstm(DRIVER_ONLY, seed=seed)
    traffic = build_speed_lstm(TRAFFIC_AWARE, seed=seed)
    driver_count = count_parameters(driver)
    traffic_count = count_parameters(traffic)
    extra_channels = len(TRAFFIC_AWARE_CHANNELS) - len(DRIVER_ONLY_CHANNELS)
    formula = 4 * HIDDEN_SIZE * extra_channels
    difference = traffic_count - driver_count
    if difference != formula:
        raise RuntimeError(
            f"parameter difference is {difference}, not the documented "
            f"4 * {HIDDEN_SIZE} * {extra_channels} = {formula}. "
            f"{PARAMETER_DIFFERENCE_NOTE}"
        )
    if traffic.lstm.input_size != len(TRAFFIC_AWARE_CHANNELS):
        raise RuntimeError("traffic-aware LSTM dropped or added a channel")
    if driver.lstm.input_size != len(DRIVER_ONLY_CHANNELS):
        raise RuntimeError("driver-only LSTM does not match its feature order")
    return {
        "driver_only": driver_count,
        "traffic_aware": traffic_count,
        "difference": difference,
        "note": PARAMETER_DIFFERENCE_NOTE,
    }


@dataclass
class ChannelScaler:
    """Per-channel mean and scale fit on the rows passed to :meth:`fit`.

    ``rows`` is ``(n_rows, n_features)`` or ``(n_rows, time, n_features)``.
    The leading axis is the example axis. Statistics use every time step of
    those rows and no other rows. ``scale`` is the population standard
    deviation, or 1 when a channel is constant on the fitted rows.
    """

    mean: np.ndarray
    scale: np.ndarray
    n_rows: int

    @classmethod
    def fit(cls, rows: np.ndarray) -> ChannelScaler:
        data = np.asarray(rows, dtype=np.float64)
        if data.ndim < 2:
            raise ValueError("rows must have a row axis and a feature axis")
        if data.shape[0] < 1:
            raise ValueError("need at least one training row")
        if not np.isfinite(data).all():
            raise ValueError("rows contain NaN or infinite values")
        features = data.reshape(-1, data.shape[-1])
        mean = features.mean(axis=0)
        variance = ((features - mean) ** 2).mean(axis=0)
        std = np.sqrt(variance)
        scale = np.where(std < _MIN_SCALE, 1.0, std)
        return cls(mean=mean, scale=scale, n_rows=int(data.shape[0]))

    def transform(self, rows: np.ndarray) -> np.ndarray:
        data = np.asarray(rows, dtype=np.float64)
        return (data - self.mean) / self.scale

    def inverse_transform(self, rows: np.ndarray) -> np.ndarray:
        data = np.asarray(rows, dtype=np.float64)
        return data * self.scale + self.mean


@dataclass
class SpeedScaler:
    """One speed mean and scale, in km/h, fit on training rows only.

    ``rows`` has shape ``(n_rows, 8)``. Every entry is a future speed in
    km/h. All 8 horizons share this statistic because they are the same
    quantity. Validation rows must not be passed to :meth:`fit`.
    """

    mean: float
    scale: float
    n_rows: int
    units: str = "km/h"

    @classmethod
    def fit(cls, rows: np.ndarray) -> SpeedScaler:
        data = np.asarray(rows, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != FORECAST_STEPS:
            raise ValueError(f"speed rows must have shape (n_rows, {FORECAST_STEPS})")
        if data.shape[0] < 1:
            raise ValueError("need at least one training row")
        if not np.isfinite(data).all():
            raise ValueError("speed rows contain NaN or infinite values")
        mean = float(data.mean())
        variance = float(((data - mean) ** 2).mean())
        std = variance**0.5
        scale = 1.0 if std < _MIN_SCALE else std
        return cls(mean=mean, scale=scale, n_rows=int(data.shape[0]))

    def transform(self, speeds: np.ndarray) -> np.ndarray:
        data = np.asarray(speeds, dtype=np.float64)
        return (data - self.mean) / self.scale

    def inverse_transform(self, scaled: np.ndarray) -> np.ndarray:
        data = np.asarray(scaled, dtype=np.float64)
        return data * self.scale + self.mean


@dataclass
class Forecaster:
    """A stage A network plus the training-partition scalers.

    ``predict`` takes one window ``(40, channels)`` and returns 8 speeds
    in km/h. A batch ``(batch, 40, channels)`` returns ``(batch, 8)``.
    """

    model: SpeedLSTM
    input_scaler: ChannelScaler
    target_scaler: SpeedScaler
    feature_order: tuple[str, ...]
    variant: str
    model_definition_version: str
    synthetic: bool
    circuit: str
    data: str

    def predict(self, input_window: np.ndarray) -> np.ndarray:
        window = np.asarray(input_window, dtype=np.float64)
        single = window.ndim == 2
        if single:
            window = window[None, ...]
        if window.ndim != 3:
            raise ValueError(
                "input_window must have shape (40, channels) or (batch, 40, channels)"
            )
        expected_tail = (INPUT_STEPS, len(self.feature_order))
        if window.shape[1:] != expected_tail:
            raise ValueError(
                f"expected shape (batch, {expected_tail[0]}, {expected_tail[1]}) "
                f"for feature order {list(self.feature_order)}, got {window.shape}. "
                "Extra channels are not dropped."
            )
        if not np.isfinite(window).all():
            raise ValueError("input_window contains NaN or infinite values")
        scaled = self.input_scaler.transform(window)
        tensor = torch.tensor(scaled, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            scaled_speeds = self.model(tensor).detach().cpu().numpy()
        speeds = np.asarray(
            self.target_scaler.inverse_transform(scaled_speeds),
            dtype=np.float64,
        )
        if single:
            return speeds[0]
        return speeds


def save_checkpoint(path: Path, forecaster: Forecaster, record: dict) -> None:
    """Write the network, scalers, feature order, and run record.

    Smoke records have to say the data is synthetic. The label is stored
    in the checkpoint, not only in the filename.
    """

    if forecaster.model_definition_version != MODEL_DEFINITION_VERSION:
        raise ValueError("refusing to save a checkpoint for a different model version")
    label = "synthetic" if forecaster.synthetic else "recorded"
    if forecaster.data != label:
        raise ValueError("forecaster data label does not match the synthetic flag")
    if record.get("smoke") and label != "synthetic":
        raise ValueError("a smoke checkpoint must be labeled synthetic")
    if record.get("data") not in (None, label):
        raise ValueError("run record data label does not match the checkpoint")
    payload = {
        "model_definition_version": forecaster.model_definition_version,
        "feature_order": list(forecaster.feature_order),
        "variant": forecaster.variant,
        "synthetic": bool(forecaster.synthetic),
        "data": label,
        "label": label,
        "circuit": forecaster.circuit,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "input_steps": INPUT_STEPS,
        "forecast_steps": FORECAST_STEPS,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "state_dict": {
            key: value.detach().cpu().clone()
            for key, value in forecaster.model.state_dict().items()
        },
        "input_scaler": {
            "mean": forecaster.input_scaler.mean.astype(np.float64),
            "scale": forecaster.input_scaler.scale.astype(np.float64),
            "n_rows": int(forecaster.input_scaler.n_rows),
            "feature_order": list(forecaster.feature_order),
        },
        "target_scaler": {
            "mean": float(forecaster.target_scaler.mean),
            "scale": float(forecaster.target_scaler.scale),
            "n_rows": int(forecaster.target_scaler.n_rows),
            "units": "km/h",
        },
        "record": record,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_forecaster(path: Path) -> Forecaster:
    """Load a checkpoint written by :func:`save_checkpoint`."""

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    version = payload.get("model_definition_version")
    if version != MODEL_DEFINITION_VERSION:
        raise ValueError(
            f"checkpoint version {version!r} does not match "
            f"{MODEL_DEFINITION_VERSION!r}"
        )
    feature_order = tuple(payload["feature_order"])
    variant = variant_for_channels(feature_order)
    if payload.get("variant") != variant:
        raise ValueError("checkpoint variant does not match its feature order")
    if (
        payload.get("hidden_size") != HIDDEN_SIZE
        or payload.get("num_layers") != NUM_LAYERS
        or payload.get("dropout") != DROPOUT
        or payload.get("forecast_steps") != FORECAST_STEPS
        or payload.get("input_steps") != INPUT_STEPS
    ):
        raise ValueError("checkpoint architecture does not match this model version")
    label = "synthetic" if payload.get("synthetic") else "recorded"
    if payload.get("data") != label or payload.get("label") != label:
        raise ValueError("checkpoint synthetic label is inconsistent")
    model = SpeedLSTM(n_channels=len(feature_order))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    input_state = payload["input_scaler"]
    target_state = payload["target_scaler"]
    if tuple(input_state["feature_order"]) != feature_order:
        raise ValueError("input scaler feature order does not match the checkpoint")
    if target_state.get("units") != "km/h":
        raise ValueError("target scaler units must be km/h")
    input_scaler = ChannelScaler(
        mean=np.asarray(input_state["mean"], dtype=np.float64),
        scale=np.asarray(input_state["scale"], dtype=np.float64),
        n_rows=int(input_state["n_rows"]),
    )
    target_scaler = SpeedScaler(
        mean=float(target_state["mean"]),
        scale=float(target_state["scale"]),
        n_rows=int(target_state["n_rows"]),
        units="km/h",
    )
    if input_scaler.mean.shape != (len(feature_order),):
        raise ValueError("input scaler mean does not match the feature order")
    if input_scaler.scale.shape != (len(feature_order),):
        raise ValueError("input scaler scale does not match the feature order")
    return Forecaster(
        model=model,
        input_scaler=input_scaler,
        target_scaler=target_scaler,
        feature_order=feature_order,
        variant=variant,
        model_definition_version=MODEL_DEFINITION_VERSION,
        synthetic=bool(payload["synthetic"]),
        circuit=str(payload["circuit"]),
        data=label,
    )
