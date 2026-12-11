"""Turn a cached FastF1 race into the lap table the window builder consumes.

Training loads the train and validation seasons only. The test season is
refused here, so a training command cannot score it by accident.

Lap progress is the distance driven since the start of that lap, divided
by the published circuit length. Distance at a sample uses that sample's
speed and the time since the previous sample (the first interval starts
at the lap start). A later sample does not change an earlier distance,
and the length is not the maximum distance in the lap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.f1_forecasting.manifest import SPLITS

# FIA Grand Prix circuit length in metres. This is the published layout
# length, not a distance measured from a lap in this dataset.
PUBLISHED_CIRCUIT_LENGTH_M: dict[str, float] = {
    "Silverstone": 5891.0,
}


def training_seasons() -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(train years, validation years)``. Test years are omitted."""

    train = tuple(year for year, split in sorted(SPLITS.items()) if split == "train")
    val = tuple(year for year, split in sorted(SPLITS.items()) if split == "val")
    test = tuple(year for year, split in sorted(SPLITS.items()) if split == "test")
    if not train or not val:
        raise ValueError("the split needs both a train year and a validation year")
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError("a season is assigned to more than one split")
    return train, val


def refuse_test_season(season: int) -> None:
    """Raise when ``season`` is the held-out test year."""

    if SPLITS.get(season) == "test":
        raise ValueError(
            f"{season} is the held-out test season and is not loaded for training"
        )


def lap_distance_m(
    session_time_s: np.ndarray,
    speed_kmh: np.ndarray,
    lap_start_s: float,
) -> np.ndarray:
    """Meters from the lap start, using each sample's own speed.

    Samples must already be in time order. The first interval runs from
    ``lap_start_s`` to the first sample. Each later interval uses the time
    since the previous sample and that later sample's speed, so changing a
    later speed leaves earlier distances unchanged.
    """

    time_s = np.asarray(session_time_s, dtype=np.float64)
    speed = np.asarray(speed_kmh, dtype=np.float64)
    if time_s.ndim != 1 or speed.shape != time_s.shape:
        raise ValueError("session_time_s and speed_kmh must share shape (samples,)")
    if time_s.size == 0:
        raise ValueError("lap distance needs at least one sample")
    if not np.isfinite(time_s).all() or not np.isfinite(speed).all():
        raise ValueError("lap time and speed must be finite")
    if not np.isfinite(lap_start_s):
        raise ValueError("lap_start_s must be finite")
    lap_time = time_s - float(lap_start_s)
    if np.any(lap_time < -1e-9):
        raise ValueError("a sample is earlier than the lap start")
    dt = np.empty(time_s.size, dtype=np.float64)
    dt[0] = lap_time[0]
    if time_s.size > 1:
        dt[1:] = np.diff(lap_time)
    if np.any(dt < -1e-9):
        raise ValueError("session times must be sorted within the lap")
    return np.cumsum(speed / 3.6 * dt)


def lap_rows(
    telemetry: pd.DataFrame,
    *,
    weekend: str,
    session: str,
    driver: str,
    lap: int,
    lap_start_s: float,
    track_length_m: float,
) -> pd.DataFrame:
    """One lap's rows for :func:`src.f1_forecasting.windows.build_windows`.

    ``telemetry`` needs ``SessionTime``, ``Speed``, ``Throttle``, ``Brake``,
    ``RPM``, and ``nGear``. ``SessionTime`` is a timedelta from the session
    start, or a float already in seconds. Brake is stored as 0 or 1.
    """

    if not np.isfinite(track_length_m) or track_length_m <= 0:
        raise ValueError("track_length_m must be finite and positive")
    required = ("SessionTime", "Speed", "Throttle", "Brake", "RPM", "nGear")
    missing = [name for name in required if name not in telemetry.columns]
    if missing:
        raise ValueError(f"telemetry is missing columns: {', '.join(missing)}")
    if len(telemetry) == 0:
        raise ValueError("telemetry has no rows")

    time_s = _session_seconds(telemetry["SessionTime"])
    order = np.argsort(time_s, kind="mergesort")
    time_s = time_s[order]
    speed = _numeric(telemetry["Speed"])[order]
    throttle = _numeric(telemetry["Throttle"])[order]
    brake = _brake_flag(telemetry["Brake"].to_numpy()[order])
    rpm = _numeric(telemetry["RPM"])[order]
    gear = _numeric(telemetry["nGear"])[order]
    distance = lap_distance_m(time_s, speed, lap_start_s)
    return pd.DataFrame(
        {
            "weekend": weekend,
            "session": session,
            "driver": driver,
            "lap": int(lap),
            "time": time_s,
            "speed": speed,
            "throttle": throttle,
            "brake": brake,
            "rpm": rpm,
            "gear": gear,
            "distance": distance,
            "track_length": float(track_length_m),
        }
    )


def load_training_lap_table(circuit: str):
    """Load train and validation races for ``circuit``. The test year stays unread.

    Returns ``(frame, info)``. ``info`` records the seasons actually loaded
    and the published track length used for lap progress.
    """

    if circuit not in PUBLISHED_CIRCUIT_LENGTH_M:
        raise ValueError(
            f"no published circuit length is recorded for {circuit}. "
            "Refusing to divide by a distance taken from a lap."
        )
    train_years, val_years = training_seasons()
    frames = []
    skipped: list[str] = []
    for season in train_years + val_years:
        refuse_test_season(season)
        print(f"loading {circuit} {season} ({SPLITS[season]})", flush=True)
        frame, season_skipped = load_race_lap_table(circuit, season)
        skipped.extend(season_skipped)
        print(
            f"  rows={len(frame)} laps={frame.groupby(['driver', 'lap']).ngroups}",
            flush=True,
        )
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"no laps loaded for {circuit}")
    table = pd.concat(frames, ignore_index=True)
    info = {
        "circuit": circuit,
        "train_seasons": list(train_years),
        "val_seasons": list(val_years),
        "test_seasons_loaded": False,
        "track_length_m": PUBLISHED_CIRCUIT_LENGTH_M[circuit],
        "lap_progress": (
            "distance integrated from the lap start with each sample's own "
            "speed, divided by the published circuit length in metres"
        ),
        "filters": "complete lap, green flag, no pit entry or exit, dry",
        "skipped_drivers": skipped,
        "source": "FastF1",
    }
    return table, info


def load_race_lap_table(circuit: str, season: int) -> tuple[pd.DataFrame, list[str]]:
    """Usable laps for one race. Raises when ``season`` is the test split."""

    refuse_test_season(season)
    if circuit not in PUBLISHED_CIRCUIT_LENGTH_M:
        raise ValueError(f"no published circuit length is recorded for {circuit}")

    import fastf1

    from src.f1_forecasting.download import CACHE_DIR, _find_event, _load_session
    from src.f1_forecasting.manifest import (
        CIRCUIT_EVENTS,
        SESSION,
        lap_filters,
        missing_parts,
        weekend_id,
    )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    fastf1.set_log_level("WARNING")

    event = _find_event(season, **CIRCUIT_EVENTS[circuit])
    session = fastf1.get_session(season, int(event["RoundNumber"]), SESSION)
    _load_session(session)
    missing = missing_parts(session)
    if missing:
        raise RuntimeError(
            f"{circuit} {season} is missing {', '.join(missing)} and cannot be used for training"
        )

    length = PUBLISHED_CIRCUIT_LENGTH_M[circuit]
    weekend = weekend_id(season, circuit)
    filters = lap_filters(session.laps, session.weather_data)
    usable = session.laps.loc[filters["dry"].to_numpy()]
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []
    for driver_number, laps in usable.groupby("DriverNumber", sort=False):
        car = _car_data(session, driver_number)
        driver = str(laps["Driver"].iloc[0])
        if car is None or len(car) == 0:
            skipped.append(f"{season}:{driver}")
            continue
        frames.extend(
            _driver_laps(
                car,
                laps,
                weekend=weekend,
                session_name=SESSION,
                driver=driver,
                track_length_m=length,
            )
        )
    if not frames:
        raise RuntimeError(f"{circuit} {season} produced no usable lap rows")
    return pd.concat(frames, ignore_index=True), skipped


def _driver_laps(
    car: pd.DataFrame,
    laps: pd.DataFrame,
    *,
    weekend: str,
    session_name: str,
    driver: str,
    track_length_m: float,
) -> list[pd.DataFrame]:
    time_s = _session_seconds(car["SessionTime"])
    frames = []
    for lap in laps.itertuples(index=False):
        start = _timestamp_seconds(lap.LapStartTime)
        end = _timestamp_seconds(lap.Time)
        if start is None or end is None or end < start:
            continue
        positions = np.flatnonzero((time_s >= start) & (time_s <= end))
        if positions.size == 0:
            continue
        sliced = car.iloc[positions]
        if len(sliced) == 0:
            continue
        frames.append(
            lap_rows(
                sliced,
                weekend=weekend,
                session=session_name,
                driver=driver,
                lap=int(lap.LapNumber),
                lap_start_s=start,
                track_length_m=track_length_m,
            )
        )
    return frames


def _car_data(session, driver_number):
    car_data = session.car_data
    keys = [driver_number, str(driver_number)]
    text = str(driver_number)
    if text.isdigit():
        keys.append(int(text))
    for key in keys:
        try:
            if key in car_data:
                return car_data[key]
        except TypeError:
            continue
    return None


def _session_seconds(values) -> np.ndarray:
    if isinstance(values, pd.Series) and pd.api.types.is_timedelta64_dtype(values):
        return values.dt.total_seconds().to_numpy(dtype=np.float64)
    array = np.asarray(values)
    if np.issubdtype(array.dtype, np.timedelta64):
        return array.astype("timedelta64[ns]").astype(np.float64) / 1e9
    return np.asarray(array, dtype=np.float64)


def _timestamp_seconds(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "total_seconds"):
        return float(value.total_seconds())
    number = float(value)
    if not np.isfinite(number):
        return None
    return number


def _numeric(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)


def _brake_flag(values: np.ndarray) -> np.ndarray:
    if values.dtype == bool:
        return values.astype(np.float64)
    numeric = np.asarray(values, dtype=np.float64)
    if numeric.size and np.nanmax(np.abs(numeric)) > 1:
        return (numeric > 0).astype(np.float64)
    return numeric
