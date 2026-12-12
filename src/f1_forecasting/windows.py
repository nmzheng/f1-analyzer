"""Build causal forecasting windows from a lap table.

The table is one row per telemetry reading. This module resamples each
driver lap onto the 4 Hz grid the speed LSTM consumes and cuts windows
with the Silverstone pilot settings: 10 seconds of history (40 steps),
2 seconds of future speed (8 steps), stride 1 second, maximum reading
age 0.5 seconds.

No FastF1 session is loaded here. The caller supplies the rows.

Grid rule
---------
Each lap is grouped by weekend, session, driver, and lap, then sorted by
``time`` (seconds). Grid times start at that lap's first reading and step
by ``1 / sample_rate_hz`` through the last time that is still at or before
the lap's last reading. At a grid time ``t``, every channel is copied from
the newest row with ``time <= t``. The row is stale when ``t - time`` is
older than ``max_age_seconds`` (age equal to 0.5 seconds is kept). A future
row is never interpolated into that grid point, and channels are not mixed
across rows.

Lap progress
------------
A provided ``lap_progress`` column is copied from that past row. If it is
absent, progress is that row's ``distance`` divided by a track length: the
``track_length`` argument, or a ``track_length`` / ``lap_length`` column.
The length is never the maximum distance in the lap and never a later
row's position.

Traffic
-------
Optional lap-table columns, in this order, map onto the model's extra
channels:

- ``gap_m`` → ``distance_to_car_ahead``
- ``ahead_speed`` → ``car_ahead_speed``
- ``relative_speed`` → ``relative_speed``
- ``ahead_throttle`` → ``car_ahead_throttle``
- ``ahead_brake`` → ``car_ahead_brake``
- ``ahead_rpm`` → ``car_ahead_rpm``
- ``ahead_gear`` → ``car_ahead_gear``
- ``ahead_valid`` → ``car_ahead_valid``

The model names are accepted as aliases. All eight are required together.

When ``ahead_valid`` is 0, that input step's eight traffic channels are
set to 0, including a gap of 0. The window is kept. A zero gap is a real
distance only where ``ahead_valid`` is 1. This is not a rejection.

When ``ahead_id`` (alias ``car_ahead_id``) changes between two input steps
that both have ``ahead_valid != 0``, the window is rejected. An identity
change after the cutoff does not reject the window. Steps with
``ahead_valid == 0`` are not a car identity.

Pits
----
An ``in_pit`` column, when present, rejects a window if any of the 40
input steps or 8 target steps is in the pit. Absent column: nothing is
removed for pits.

Candidates and counts
---------------------
A candidate cutoff is the last input step of a span that lies entirely on
one lap's grid: 40 steps of history ending at the cutoff and 8 target
speeds strictly after it. The first cutoff is the 40th grid step. Later
cutoffs advance by the stride. Laps shorter than that span produce no
candidates and no rejection count.

Each candidate is counted once, under the first filter that removes it:

1. ``gap`` — a grid point in the 48-step span has no reading within the
   maximum age.
2. ``pit`` — a grid point in that span is in the pit.
3. ``traffic_identity`` — the input history names more than one car ahead.
4. ``missing`` — a fresh driver channel is non-finite, or a traffic step
   with ``ahead_valid != 0`` is still non-finite after the zeroing rule.

Kept windows are not included in the counts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.f1_forecasting.model import (
    DRIVER_ONLY_CHANNELS,
    FORECAST_STEPS,
    INPUT_STEPS,
    SAMPLE_RATE_HZ,
    TRAFFIC_AWARE_CHANNELS,
)

# Pilot maximum age. A reading exactly this old is still usable.
MAX_AGE_SECONDS = 0.5
STRIDE_SECONDS = 1.0

REJECTION_FILTERS = ("gap", "pit", "traffic_identity", "missing")

# Lap-table name, then the model-channel alias.
_TRAFFIC_FIELDS = (
    ("gap_m", "distance_to_car_ahead"),
    ("ahead_speed", "car_ahead_speed"),
    ("relative_speed", "relative_speed"),
    ("ahead_throttle", "car_ahead_throttle"),
    ("ahead_brake", "car_ahead_brake"),
    ("ahead_rpm", "car_ahead_rpm"),
    ("ahead_gear", "car_ahead_gear"),
    ("ahead_valid", "car_ahead_valid"),
)

_ID_COLUMNS = ("weekend", "session", "driver", "lap", "time")
_DRIVER_COLUMNS = ("speed", "throttle", "brake", "rpm", "gear")
_LENGTH_COLUMNS = ("track_length", "lap_length")
_AHEAD_ID_COLUMNS = ("ahead_id", "car_ahead_id")
_PIT_COLUMNS = ("in_pit",)


@dataclass(frozen=True)
class ExampleId:
    """One kept window. ``cutoff_time`` is the last input sample, in seconds."""

    weekend: str
    session: str
    driver: str
    lap: int | str
    cutoff_time: float


@dataclass(frozen=True)
class ForecastWindows:
    """Tensors the stage A trainer consumes, plus the ids and filter counts.

    ``inputs`` has shape ``(n, input_steps, channels)`` and ``targets`` has
    shape ``(n, forecast_steps)``. ``targets`` are speed, in the same units
    as the lap table, strictly after the cutoff. ``rejections`` counts
    candidate windows removed by each filter. It is not a guess.
    """

    inputs: np.ndarray
    targets: np.ndarray
    example_ids: tuple[ExampleId, ...]
    channels: tuple[str, ...]
    rejections: dict[str, int]


def build_windows(
    laps,
    *,
    sample_rate_hz: float = SAMPLE_RATE_HZ,
    input_steps: int = INPUT_STEPS,
    forecast_steps: int = FORECAST_STEPS,
    stride_seconds: float = STRIDE_SECONDS,
    max_age_seconds: float = MAX_AGE_SECONDS,
    track_length: float | None = None,
) -> ForecastWindows:
    """Resample ``laps`` and cut non-overlapping-in-identity forecast windows.

    ``laps`` is a DataFrame or a column mapping. Required columns are
    ``weekend``, ``session``, ``driver``, ``lap``, ``time``, ``speed``,
    ``throttle``, ``brake``, ``rpm``, and ``gear``, plus ``lap_progress``
    or ``distance`` with a track length. See the module docstring for the
    traffic columns and the rejection rules.
    """

    _check_settings(
        sample_rate_hz=sample_rate_hz,
        input_steps=input_steps,
        forecast_steps=forecast_steps,
        stride_seconds=stride_seconds,
        max_age_seconds=max_age_seconds,
    )
    frame = _prepare_frame(laps, track_length)
    channels = _channel_names(frame)
    stride_steps = int(round(stride_seconds * sample_rate_hz))
    rejections = {name: 0 for name in REJECTION_FILTERS}
    windows: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    example_ids: list[ExampleId] = []

    if len(frame) == 0:
        return _pack(windows, targets, example_ids, channels, rejections, input_steps, forecast_steps)

    columns = _columns(frame)
    groups: dict[tuple, list[int]] = {}
    for row_index, key in enumerate(_group_keys(frame)):
        groups.setdefault(key, []).append(row_index)

    for key in sorted(groups, key=_group_sort_key):
        order = np.asarray(groups[key], dtype=int)
        times = columns["time"][order]
        time_order = np.argsort(times, kind="mergesort")
        order = order[time_order]
        _append_lap_windows(
            key=key,
            order=order,
            columns=columns,
            sample_rate_hz=sample_rate_hz,
            input_steps=input_steps,
            forecast_steps=forecast_steps,
            stride_steps=stride_steps,
            max_age_seconds=max_age_seconds,
            rejections=rejections,
            windows=windows,
            targets=targets,
            example_ids=example_ids,
        )

    return _pack(windows, targets, example_ids, channels, rejections, input_steps, forecast_steps)


def _check_settings(
    *,
    sample_rate_hz: float,
    input_steps: int,
    forecast_steps: int,
    stride_seconds: float,
    max_age_seconds: float,
) -> None:
    if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, (int, float)):
        raise TypeError("sample_rate_hz must be a number")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    for name, value in (("input_steps", input_steps), ("forecast_steps", forecast_steps)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive int")
    if isinstance(stride_seconds, bool) or not isinstance(stride_seconds, (int, float)):
        raise TypeError("stride_seconds must be a number")
    if stride_seconds <= 0:
        raise ValueError("stride_seconds must be positive")
    stride_steps = stride_seconds * float(sample_rate_hz)
    if abs(stride_steps - round(stride_steps)) > 1e-8 or int(round(stride_steps)) < 1:
        raise ValueError("stride_seconds must cover a positive whole number of samples")
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, (int, float)):
        raise TypeError("max_age_seconds must be a number")
    if max_age_seconds < 0:
        raise ValueError("max_age_seconds must be >= 0")


def _prepare_frame(laps, track_length: float | None) -> pd.DataFrame:
    frame = _as_frame(laps)
    required = _ID_COLUMNS + _DRIVER_COLUMNS
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(f"lap table is missing columns: {', '.join(missing)}")
    _reject_partial_traffic(frame)
    if "lap_progress" not in frame.columns:
        frame = frame.copy()
        frame["lap_progress"] = _progress_from_distance(frame, track_length)
    times = _numeric(frame, "time")
    if not np.isfinite(times).all():
        raise ValueError("time must be finite for every row")
    return frame


def _as_frame(laps) -> pd.DataFrame:
    if isinstance(laps, pd.DataFrame):
        return laps.copy()
    if isinstance(laps, dict):
        return pd.DataFrame(laps)
    return pd.DataFrame(list(laps))


def _reject_partial_traffic(frame: pd.DataFrame) -> None:
    present = [aliases[0] for aliases in _TRAFFIC_FIELDS if _find_column(frame, aliases) is not None]
    if present and len(present) != len(_TRAFFIC_FIELDS):
        expected = ", ".join(aliases[0] for aliases in _TRAFFIC_FIELDS)
        raise ValueError(
            "traffic columns must be provided together "
            f"({expected}). Found {', '.join(present)}."
        )


def _progress_from_distance(frame: pd.DataFrame, track_length: float | None) -> np.ndarray:
    """Fraction of the lap from each row's own distance. No later row is read."""

    if "distance" not in frame.columns:
        raise ValueError(
            "each row needs lap_progress, or distance plus a track length. "
            "The length is not taken from a later row or from the end of the lap."
        )
    distance = _numeric(frame, "distance")
    length = _track_length(frame, track_length)
    if np.any(~np.isfinite(length) | (length <= 0)):
        raise ValueError("track length must be finite and positive on every row")
    return distance / length


def _track_length(frame: pd.DataFrame, track_length: float | None) -> np.ndarray:
    if track_length is not None:
        if isinstance(track_length, bool) or not isinstance(track_length, (int, float)):
            raise TypeError("track_length must be a number")
        return np.full(len(frame), float(track_length), dtype=np.float64)
    for name in _LENGTH_COLUMNS:
        if name in frame.columns:
            return _numeric(frame, name)
    raise ValueError(
        "distance needs a track_length argument or a track_length / lap_length column. "
        "Refusing to divide by a later position or by the end-of-lap distance."
    )


def _channel_names(frame: pd.DataFrame) -> tuple[str, ...]:
    if _find_column(frame, _TRAFFIC_FIELDS[0]) is None:
        return DRIVER_ONLY_CHANNELS
    return TRAFFIC_AWARE_CHANNELS


def _find_column(frame: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name in frame.columns:
            return name
    return None


def _columns(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    columns: dict[str, np.ndarray] = {
        "time": _numeric(frame, "time"),
        "speed": _numeric(frame, "speed"),
        "throttle": _numeric(frame, "throttle"),
        "brake": _numeric(frame, "brake"),
        "rpm": _numeric(frame, "rpm"),
        "gear": _numeric(frame, "gear"),
        "lap_progress": _numeric(frame, "lap_progress"),
    }
    pit_name = _find_column(frame, _PIT_COLUMNS)
    if pit_name is None:
        columns["in_pit"] = np.zeros(len(frame), dtype=bool)
    else:
        columns["in_pit"] = _as_flag(_numeric(frame, pit_name))
    if _find_column(frame, _TRAFFIC_FIELDS[0]) is not None:
        for aliases in _TRAFFIC_FIELDS:
            name = _find_column(frame, aliases)
            if name is None:
                raise ValueError(f"traffic column {aliases[0]} disappeared")
            columns[aliases[0]] = _numeric(frame, name)
        id_name = _find_column(frame, _AHEAD_ID_COLUMNS)
        if id_name is None:
            columns["ahead_id"] = np.array([None] * len(frame), dtype=object)
        else:
            columns["ahead_id"] = frame[id_name].to_numpy()
    return columns


def _numeric(frame: pd.DataFrame, name: str) -> np.ndarray:
    values = frame[name].to_numpy()
    if values.dtype == bool:
        return values.astype(np.float64)
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"column {name} must be numeric") from exc


def _group_keys(frame: pd.DataFrame) -> list[tuple]:
    weekend = frame["weekend"].to_numpy()
    session = frame["session"].to_numpy()
    driver = frame["driver"].to_numpy()
    lap = frame["lap"].to_numpy()
    return [
        (str(weekend[i]), str(session[i]), str(driver[i]), _as_lap(lap[i]))
        for i in range(len(frame))
    ]


def _as_lap(value) -> int | str:
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and math.isfinite(float(value)):
        number = float(value)
        if number.is_integer():
            return int(number)
        return str(number)
    return str(value)


def _group_sort_key(key: tuple):
    weekend, session, driver, lap = key
    if isinstance(lap, int):
        return (weekend, session, driver, 0, lap)
    return (weekend, session, driver, 1, str(lap))


def _append_lap_windows(
    *,
    key: tuple,
    order: np.ndarray,
    columns: dict[str, np.ndarray],
    sample_rate_hz: float,
    input_steps: int,
    forecast_steps: int,
    stride_steps: int,
    max_age_seconds: float,
    rejections: dict[str, int],
    windows: list[np.ndarray],
    targets: list[np.ndarray],
    example_ids: list[ExampleId],
) -> None:
    times = columns["time"][order]
    if len(times) == 0:
        return
    grid = _grid_times(float(times[0]), float(times[-1]), sample_rate_hz)
    position, fresh = _causal_index(times, grid, max_age_seconds)
    driver = np.column_stack(
        [
            columns["speed"][order],
            columns["throttle"][order],
            columns["brake"][order],
            columns["rpm"][order],
            columns["gear"][order],
            columns["lap_progress"][order],
        ]
    )
    traffic = _traffic_block(columns, order) if "gap_m" in columns else None
    ahead_code = _identity_codes(columns["ahead_id"][order], traffic[:, -1]) if traffic is not None else None
    in_pit = columns["in_pit"][order]
    n_grid = len(grid)
    last_cutoff = n_grid - 1 - forecast_steps
    first_cutoff = input_steps - 1
    if last_cutoff < first_cutoff:
        return

    for cutoff in range(first_cutoff, last_cutoff + 1, stride_steps):
        span = np.arange(cutoff - input_steps + 1, cutoff + forecast_steps + 1)
        if not fresh[span].all():
            rejections["gap"] += 1
            continue
        rows = position[span]
        if np.any(in_pit[rows]):
            rejections["pit"] += 1
            continue
        input_rows = rows[:input_steps]
        target_rows = rows[input_steps:]
        if ahead_code is not None and _codes_change(ahead_code[input_rows]):
            rejections["traffic_identity"] += 1
            continue
        window = _compose_window(driver[input_rows], None if traffic is None else traffic[input_rows])
        target = driver[target_rows, 0].astype(np.float64, copy=False)
        if not np.isfinite(window).all() or not np.isfinite(target).all():
            rejections["missing"] += 1
            continue
        weekend, session, driver_id, lap = key
        windows.append(window)
        targets.append(target)
        example_ids.append(
            ExampleId(
                weekend=weekend,
                session=session,
                driver=driver_id,
                lap=lap,
                cutoff_time=float(grid[cutoff]),
            )
        )


def _grid_times(t0: float, t1: float, sample_rate_hz: float) -> np.ndarray:
    """4 Hz times from the first reading through the last one still on the grid.

    Grid times after the lap's last reading are not created. A point in a
    hole in the middle stays on this grid and is marked stale separately.
    """

    if t1 < t0:
        raise ValueError("lap times go backwards")
    n_intervals = int(round((t1 - t0) * sample_rate_hz))
    grid = t0 + np.arange(n_intervals + 1, dtype=np.float64) / float(sample_rate_hz)
    return grid[grid <= t1 + 1e-8]


def _causal_index(
    sample_times: np.ndarray,
    grid_times: np.ndarray,
    max_age_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Index of the newest row at or before each grid time, and whether it is fresh.

    ``searchsorted(..., side='right') - 1`` is the last sample with
    ``time <= grid time``. The sample after the grid time is not a candidate,
    so a future reading cannot be interpolated in.
    """

    position = np.searchsorted(sample_times, grid_times, side="right") - 1
    age = np.full(grid_times.shape, np.inf, dtype=np.float64)
    has_row = position >= 0
    age[has_row] = grid_times[has_row] - sample_times[position[has_row]]
    # Older than the maximum age is rejected. Age equal to the maximum is kept.
    fresh = has_row & (age >= -1e-9) & (age <= max_age_seconds + 1e-9)
    return position, fresh


def _traffic_block(columns: dict[str, np.ndarray], order: np.ndarray) -> np.ndarray:
    stacked = [columns[aliases[0]][order] for aliases in _TRAFFIC_FIELDS]
    return np.column_stack(stacked)


def _identity_changes(ahead_id: np.ndarray, ahead_valid: np.ndarray) -> bool:
    """True when the input history contains two real car-ahead identities.

    ``ahead_valid == 0`` is not an identity. Callers pass only the input
    rows, so a change on the forecast horizon is invisible here.
    """

    seen: set[str] = set()
    for identity, flag in zip(ahead_id, ahead_valid):
        if not _is_on(flag):
            continue
        token = _identity_token(identity)
        if token is None:
            continue
        seen.add(token)
        if len(seen) > 1:
            return True
    return False


def _identity_codes(ahead_id: np.ndarray, ahead_valid: np.ndarray) -> np.ndarray:
    """One integer per row: the car-ahead identity, or -1 where it is not a real identity.

    Same rules as :func:`_identity_changes`, applied once per row instead
    of once per row per window.
    """

    codes: dict[str, int] = {}
    out = np.full(len(ahead_id), -1, dtype=np.int64)
    for index, (identity, flag) in enumerate(zip(ahead_id, ahead_valid)):
        if _is_on(flag):
            token = _identity_token(identity)
            if token is not None:
                out[index] = codes.setdefault(token, len(codes))
    return out


def _codes_change(codes: np.ndarray) -> bool:
    """True when the codes name more than one real identity (``-1`` is ignored)."""

    real = codes[codes >= 0]
    return bool(real.size) and bool(np.any(real != real[0]))


def _compose_window(driver: np.ndarray, traffic: np.ndarray | None) -> np.ndarray:
    """Stack driver channels and, when present, zero invalid traffic steps."""

    if traffic is None:
        return np.asarray(driver, dtype=np.float64)
    block = np.concatenate(
        [np.asarray(driver, dtype=np.float64), np.asarray(traffic, dtype=np.float64)],
        axis=1,
    )
    flags = block[:, -1]
    invalid = ~_as_flag(flags)
    # Zero the measurements and the flag together. A gap of 0 left over from
    # the raw row is then paired with ahead_valid 0, not with a real car.
    block[invalid, driver.shape[1] :] = 0.0
    valid = ~invalid
    block[valid, -1] = 1.0
    return block


def _as_flag(values: np.ndarray) -> np.ndarray:
    number = np.asarray(values, dtype=np.float64)
    return np.isfinite(number) & (number != 0.0)


def _is_on(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number != 0.0


def _identity_token(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return None
        if number.is_integer():
            return str(int(number))
        return repr(number)
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return text


def _pack(
    windows: list[np.ndarray],
    targets: list[np.ndarray],
    example_ids: list[ExampleId],
    channels: tuple[str, ...],
    rejections: dict[str, int],
    input_steps: int,
    forecast_steps: int,
) -> ForecastWindows:
    if windows:
        inputs = np.stack(windows).astype(np.float64, copy=False)
        target_array = np.stack(targets).astype(np.float64, copy=False)
    else:
        inputs = np.zeros((0, input_steps, len(channels)), dtype=np.float64)
        target_array = np.zeros((0, forecast_steps), dtype=np.float64)
    if inputs.shape[0] != target_array.shape[0] or inputs.shape[0] != len(example_ids):
        raise RuntimeError("window build mismatched the example axis")
    if inputs.ndim != 3 or target_array.ndim != 2:
        raise RuntimeError("window build produced unexpected ranks")
    if inputs.shape[1:] != (input_steps, len(channels)):
        raise RuntimeError("window build produced an unexpected input shape")
    if target_array.shape[1] != forecast_steps:
        raise RuntimeError("window build produced an unexpected target shape")
    return ForecastWindows(
        inputs=inputs,
        targets=target_array,
        example_ids=tuple(example_ids),
        channels=tuple(channels),
        rejections=dict(rejections),
    )
