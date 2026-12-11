"""Causal car-ahead columns for the traffic-aware lap table.

Who is ahead, and the along-track gap, are supplied by the caller. On
recorded laps that caller is FastF1's single-lap ``calculate_driver_ahead``.
This module does not load a session.

The other car's speed, throttle, brake, rpm, and gear are copied from
that car's newest sample at or before the ego sample. A sample strictly
after the ego time is never used. A sample older than ``max_age_seconds``
is not used either. Age equal to the maximum is kept, matching the window
builder.

When the car ahead is unknown, or a channel cannot be aligned under that
rule, ``ahead_valid`` is 0 and the traffic measurements are missing. A
missing gap is not stored as 0. The window builder zeros those eight
channels when it sees ``ahead_valid`` 0, and it keeps the window.

``relative_speed`` is the ego speed minus the aligned ahead speed, in the
same units as ``speed``. It is only filled when ``ahead_valid`` is 1.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Same cap as ``windows.MAX_AGE_SECONDS``. A reading exactly this old is kept.
MAX_AHEAD_AGE_SECONDS = 0.5

_CAR_COLUMNS = ("time", "speed", "throttle", "brake", "rpm", "gear")


def causal_lookup_index(
    sample_times: np.ndarray,
    query_times: np.ndarray,
    max_age_seconds: float = MAX_AHEAD_AGE_SECONDS,
) -> np.ndarray:
    """Index of the newest sample at or before each query time, or -1.

    ``sample_times`` must be sorted ascending. The sample after a query
    time is not a candidate, so a future reading cannot be selected.
    """

    samples = np.asarray(sample_times, dtype=np.float64)
    queries = np.asarray(query_times, dtype=np.float64)
    if samples.ndim != 1 or queries.ndim != 1:
        raise ValueError("sample_times and query_times must be one-dimensional")
    if not np.isfinite(max_age_seconds) or max_age_seconds < 0:
        raise ValueError("max_age_seconds must be finite and >= 0")
    if samples.size > 1 and np.any(np.diff(samples) < -1e-12):
        raise ValueError("sample_times must be sorted")
    if not np.isfinite(samples).all():
        raise ValueError("sample_times must be finite")
    position = np.full(queries.shape, -1, dtype=int)
    if samples.size == 0 or queries.size == 0:
        return position
    found = np.searchsorted(samples, queries, side="right") - 1
    has_row = found >= 0
    age = np.full(queries.shape, np.inf, dtype=np.float64)
    age[has_row] = queries[has_row] - samples[found[has_row]]
    # Older than the maximum age is rejected. Age equal to the maximum is kept.
    fresh = has_row & np.isfinite(queries) & (age >= -1e-9) & (age <= max_age_seconds + 1e-9)
    position[fresh] = found[fresh]
    return position


def map_ahead_identity(raw, number_to_code: dict[str, str], ego_driver: str | None) -> str | None:
    """Map a FastF1 car number to a driver code.

    An empty value is unknown. The ego car is not its own car ahead.
    ``number_to_code`` keys are car numbers. A value that is already a
    driver code is returned unchanged when it is not in the map.
    """

    key = _number_key(raw)
    if key is None:
        return None
    identity = number_to_code.get(key, key)
    if ego_driver is not None and identity == ego_driver:
        return None
    if identity is None or str(identity).strip() == "":
        return None
    return str(identity)


def attach_car_ahead(
    ego: pd.DataFrame,
    cars: dict[str, pd.DataFrame],
    *,
    ahead_id,
    gap_m,
    max_age_seconds: float = MAX_AHEAD_AGE_SECONDS,
) -> pd.DataFrame:
    """Add the traffic columns windows.py already accepts.

    ``ego`` needs ``time`` and ``speed``. ``cars`` maps an ahead identity
    to that car's samples, with columns ``time``, ``speed``, ``throttle``,
    ``brake``, ``rpm``, and ``gear``. ``ahead_id`` and ``gap_m`` are one
    entry per ego row. An unknown identity or a non-finite gap stays
    invalid: ``ahead_valid`` is 0 and ``gap_m`` is missing, not 0.

    A row is valid only when every ahead channel comes from one sample at
    or before that ego time and no older than ``max_age_seconds``.
    """

    frame = ego.copy()
    if "time" not in frame.columns or "speed" not in frame.columns:
        raise ValueError("ego table needs time and speed")
    n_rows = len(frame)
    identities = _as_identities(ahead_id, n_rows)
    gap = _as_gap(gap_m, n_rows)
    ego_speed = np.asarray(frame["speed"], dtype=np.float64)
    ego_time = np.asarray(frame["time"], dtype=np.float64)

    ahead_speed = np.full(n_rows, np.nan, dtype=np.float64)
    ahead_throttle = np.full(n_rows, np.nan, dtype=np.float64)
    ahead_brake = np.full(n_rows, np.nan, dtype=np.float64)
    ahead_rpm = np.full(n_rows, np.nan, dtype=np.float64)
    ahead_gear = np.full(n_rows, np.nan, dtype=np.float64)
    stored_gap = np.full(n_rows, np.nan, dtype=np.float64)
    relative = np.full(n_rows, np.nan, dtype=np.float64)
    valid = np.zeros(n_rows, dtype=np.float64)
    stored_id = np.array([None] * n_rows, dtype=object)

    prepared = {token: _car_arrays(sample) for token, sample in cars.items()}
    tokens = pd.unique(identities)
    for token in tokens:
        if token is None:
            continue
        car = prepared.get(token)
        if car is None:
            continue
        rows = np.flatnonzero(identities == token)
        if rows.size == 0:
            continue
        position = causal_lookup_index(car["time"], ego_time[rows], max_age_seconds)
        fresh = position >= 0
        if not fresh.any():
            continue
        chosen = rows[fresh]
        sample_at = position[fresh]
        candidate_speed = car["speed"][sample_at]
        candidate_throttle = car["throttle"][sample_at]
        candidate_brake = car["brake"][sample_at]
        candidate_rpm = car["rpm"][sample_at]
        candidate_gear = car["gear"][sample_at]
        candidate_gap = gap[chosen]
        usable = (
            np.isfinite(candidate_speed)
            & np.isfinite(candidate_throttle)
            & np.isfinite(candidate_brake)
            & np.isfinite(candidate_rpm)
            & np.isfinite(candidate_gear)
            & np.isfinite(candidate_gap)
            & (candidate_gap >= 0.0)
            & np.isfinite(ego_speed[chosen])
        )
        if not usable.any():
            continue
        keep = chosen[usable]
        ahead_speed[keep] = candidate_speed[usable]
        ahead_throttle[keep] = candidate_throttle[usable]
        ahead_brake[keep] = candidate_brake[usable]
        ahead_rpm[keep] = candidate_rpm[usable]
        ahead_gear[keep] = candidate_gear[usable]
        stored_gap[keep] = candidate_gap[usable]
        relative[keep] = ego_speed[keep] - candidate_speed[usable]
        valid[keep] = 1.0
        for index in keep:
            stored_id[index] = token

    frame["gap_m"] = stored_gap
    frame["ahead_speed"] = ahead_speed
    frame["relative_speed"] = relative
    frame["ahead_throttle"] = ahead_throttle
    frame["ahead_brake"] = ahead_brake
    frame["ahead_rpm"] = ahead_rpm
    frame["ahead_gear"] = ahead_gear
    frame["ahead_valid"] = valid
    # Keep None as None. A missing identity is not a numeric NaN gap.
    frame["ahead_id"] = pd.Series(list(stored_id), index=frame.index, dtype=object)
    return frame


def _car_arrays(sample: pd.DataFrame) -> dict[str, np.ndarray]:
    missing = [name for name in _CAR_COLUMNS if name not in sample.columns]
    if missing:
        raise ValueError(f"car-ahead table is missing columns: {', '.join(missing)}")
    time = np.asarray(sample["time"], dtype=np.float64)
    order = np.argsort(time, kind="mergesort")
    columns = {"time": time[order]}
    for name in _CAR_COLUMNS[1:]:
        columns[name] = np.asarray(sample[name], dtype=np.float64)[order]
    finite_time = np.isfinite(columns["time"])
    if not finite_time.all():
        for name in columns:
            columns[name] = columns[name][finite_time]
    return columns


def _as_identities(ahead_id, n_rows: int) -> np.ndarray:
    values = list(ahead_id)
    if len(values) != n_rows:
        raise ValueError("ahead_id must have one entry per ego row")
    return np.array([_identity(value) for value in values], dtype=object)


def _as_gap(gap_m, n_rows: int) -> np.ndarray:
    try:
        gap = np.asarray(gap_m, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("gap_m must be numeric") from exc
    if gap.shape != (n_rows,):
        raise ValueError("gap_m must have one entry per ego row")
    return gap


def _identity(value) -> str | None:
    if value is None or isinstance(value, (bool, np.bool_)):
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
        if not math.isfinite(number) or not number.is_integer():
            return None
        return str(int(number))
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "<na>"}:
        return None
    return text


def _number_key(value) -> str | None:
    text = _identity(value)
    if text is None:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        return str(int(text[:-2]))
    if text.isdigit():
        return str(int(text))
    return text
