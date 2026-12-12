"""Turn a cached FastF1 race into the lap table the window builder consumes.

Training loads the train and validation seasons only. The test season is
refused here, so a training command cannot score it by accident. Stage 4
is the one exception: :mod:`src.f1_forecasting.final_evaluate` passes a
:class:`FrozenTestAccess`, and the test season loads only when the freeze
it names still matches the source, configs and checkpoints on disk.

``traffic=True`` adds the car physically ahead. The identity and the gap
come from FastF1's ``calculate_driver_ahead`` on that single lap, not from
a multi-lap distance integration. The other car's speed, throttle, brake,
rpm, and gear are then aligned causally. An unknown car ahead is stored
with ``ahead_valid`` 0 and a missing gap, not a gap of 0.

Lap progress is the distance driven since the start of that lap, divided
by the published circuit length. Distance at a sample uses that sample's
speed and the time since the previous sample (the first interval starts
at the lap start). A later sample does not change an earlier distance,
and the length is not the maximum distance in the lap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.f1_forecasting.manifest import SPLITS
from src.f1_forecasting.traffic import (
    MAX_AHEAD_AGE_SECONDS,
    attach_car_ahead,
    causal_lookup_index,
    map_ahead_identity,
)
from src.f1_forecasting.windows import MAX_AGE_SECONDS

# FIA Grand Prix circuit length in metres. This is the published layout
# length, not a distance measured from a lap in this dataset.
PUBLISHED_CIRCUIT_LENGTH_M: dict[str, float] = {
    "Monza": 5793.0,
    "Monaco": 3337.0,
    "Silverstone": 5891.0,
    "Bahrain": 5412.0,
}


@dataclass(frozen=True)
class FrozenTestAccess:
    """A Stage 4 freeze file and the sha256 it had when it was verified.

    :func:`load_race_lap_table` re-verifies the freeze before it reads a
    test-season race, so holding one of these is not enough by itself.
    """

    freeze_path: str
    freeze_sha256: str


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


def refuse_test_season(season: int, frozen: FrozenTestAccess | None = None) -> None:
    """Raise when ``season`` is the held-out test year and no valid freeze is given.

    With ``frozen``, the freeze file is re-verified (its own hash, then the
    source, config and checkpoint hashes it records). Any mismatch raises.
    """

    if SPLITS.get(season) != "test":
        return
    if frozen is None:
        raise ValueError(
            f"{season} is the held-out test season and is not loaded for training"
        )
    from pathlib import Path

    from src.f1_forecasting.final_evaluate import verify_freeze

    verified = verify_freeze(Path(frozen.freeze_path))
    if verified["freeze_sha256"] != frozen.freeze_sha256:
        raise ValueError("the freeze file changed after it was verified")
    if season != verified["freeze"]["test_season"]:
        raise ValueError(f"the freeze does not cover season {season}")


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


def load_training_lap_table(circuit: str, *, traffic: bool = False):
    """Load train and validation races for ``circuit``. The test year stays unread.

    Returns ``(frame, info)``. ``info`` records the seasons actually loaded
    and the published track length used for lap progress. ``traffic=True``
    adds the car-ahead columns. The test season is not loaded either way.
    """

    if circuit not in PUBLISHED_CIRCUIT_LENGTH_M:
        raise ValueError(
            f"no published circuit length is recorded for {circuit}. "
            "Refusing to divide by a distance taken from a lap."
        )
    if MAX_AHEAD_AGE_SECONDS != MAX_AGE_SECONDS:
        raise RuntimeError("car-ahead age cap does not match the window builder")
    train_years, val_years = training_seasons()
    frames = []
    skipped: list[str] = []
    for season in train_years + val_years:
        refuse_test_season(season)
        print(f"loading {circuit} {season} ({SPLITS[season]})", flush=True)
        frame, season_skipped = load_race_lap_table(circuit, season, traffic=traffic)
        skipped.extend(season_skipped)
        message = f"  rows={len(frame)} laps={frame.groupby(['driver', 'lap']).ngroups}"
        if traffic:
            message += f" ahead_valid_fraction={float(frame['ahead_valid'].mean()):.4f}"
        print(message, flush=True)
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
    if traffic:
        import fastf1

        info["fastf1_version"] = fastf1.__version__
        info["traffic"] = (
            "FastF1 calculate_driver_ahead on each single lap. Ahead speed, "
            "throttle, brake, rpm, and gear are that car's latest sample at "
            f"or before the same time, at most {MAX_AGE_SECONDS} s old. "
            "A channel that cannot be aligned that way sets ahead_valid to 0. "
            "An unknown car ahead is ahead_valid 0 with a missing gap, not a gap of 0."
        )
        info["ahead_identity"] = "driver code"
        info["ahead_valid_fraction"] = float(table["ahead_valid"].mean())
    return table, info


def load_race_lap_table(
    circuit: str,
    season: int,
    *,
    traffic: bool = False,
    frozen: FrozenTestAccess | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Usable laps for one race.

    Raises when ``season`` is the test split, unless ``frozen`` names a
    Stage 4 freeze that still verifies.
    """

    refuse_test_season(season, frozen)
    if circuit not in PUBLISHED_CIRCUIT_LENGTH_M:
        raise ValueError(f"no published circuit length is recorded for {circuit}")
    path = lap_table_cache_path(circuit, season, traffic)
    if path.exists():
        return pd.read_pickle(path)
    result = _build_race_lap_table(circuit, season, traffic=traffic)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pd.to_pickle(result, partial)
    partial.replace(path)
    return result


# Modules whose code decides a lap table's content. Editing any of them,
# or changing the FastF1 version or the reading-age limit (the one value
# taken from windows.py), gives new cache keys, so a stale table is never reused.
_LAP_TABLE_SOURCES = ("laps.py", "traffic.py", "manifest.py", "download.py")


def lap_table_cache_path(circuit: str, season: int, traffic: bool):
    """Where the finished lap table for one race is cached (under data/, git-ignored).

    Recomputing the car ahead takes about 150 s per race; reading the cached
    table takes about a second. The test-season check runs before the cache
    is read, so caching does not bypass the Stage 4 freeze.
    """

    import hashlib
    from importlib.metadata import version
    from pathlib import Path

    here = Path(__file__).resolve().parent
    digest = hashlib.sha256(f"{circuit}|{season}|{traffic}|fastf1 {version('fastf1')}|{MAX_AGE_SECONDS}".encode())
    for name in _LAP_TABLE_SOURCES:
        digest.update((here / name).read_bytes())
    kind = "traffic" if traffic else "driver"
    return here.parents[1] / "data" / "lap_tables" / f"{circuit.lower()}_{season}_{kind}_{digest.hexdigest()[:16]}.pkl"


def _build_race_lap_table(circuit: str, season: int, *, traffic: bool) -> tuple[pd.DataFrame, list[str]]:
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
    # Recorded traffic uses the cache already on disk. Offline mode keeps a
    # training run from requesting another season, including the test year.
    if traffic:
        fastf1.Cache.offline_mode(True)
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
    number_to_code = _driver_code_map(session.laps) if traffic else None
    ahead_cars = _session_ahead_cars(session, number_to_code) if traffic else None
    frames: list[pd.DataFrame] = []
    skipped: list[str] = []
    for driver_number, laps in usable.groupby("DriverNumber", sort=False):
        car = _car_data(session, driver_number)
        driver = str(laps["Driver"].iloc[0])
        if car is None or len(car) == 0:
            skipped.append(f"{season}:{driver}")
            continue
        if traffic:
            print(f"  car ahead {driver} laps={len(laps)}", flush=True)
        frames.extend(
            _driver_laps(
                car,
                laps,
                weekend=weekend,
                session_name=SESSION,
                driver=driver,
                track_length_m=length,
                ahead_cars=ahead_cars,
                number_to_code=number_to_code,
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
    ahead_cars: dict[str, pd.DataFrame] | None = None,
    number_to_code: dict[str, str] | None = None,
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
        frame = lap_rows(
            sliced,
            weekend=weekend,
            session=session_name,
            driver=driver,
            lap=int(lap.LapNumber),
            lap_start_s=start,
            track_length_m=track_length_m,
        )
        if ahead_cars is not None:
            # The masked rows are this lap only. calculate_driver_ahead then
            # integrates distance on that single lap, not across the session.
            # t_start and t_end are the first and last rows, so keep time order.
            if hasattr(sliced, "calculate_driver_ahead"):
                order = np.argsort(_session_seconds(sliced["SessionTime"]), kind="mergesort")
                telemetry = sliced.iloc[order]
            else:
                telemetry = car.slice_by_time(lap.LapStartTime, lap.Time)
            frame = _with_car_ahead(
                frame,
                telemetry,
                ahead_cars=ahead_cars,
                number_to_code=number_to_code or {},
                ego_driver=driver,
            )
        frames.append(frame)
    return frames


def _with_car_ahead(
    frame: pd.DataFrame,
    telemetry,
    *,
    ahead_cars: dict[str, pd.DataFrame],
    number_to_code: dict[str, str],
    ego_driver: str,
) -> pd.DataFrame:
    """Attach one lap's car ahead. Channels that are not causal stay invalid."""

    n_rows = len(frame)
    unknown_id = np.array([None] * n_rows, dtype=object)
    unknown_gap = np.full(n_rows, np.nan, dtype=np.float64)
    if not hasattr(telemetry, "calculate_driver_ahead"):
        raise RuntimeError(
            f"{ego_driver} lap telemetry cannot calculate the car ahead"
        )
    ahead, distance, reference = telemetry.calculate_driver_ahead(return_reference=True)
    if reference is None or len(reference) == 0 or len(ahead) != len(reference):
        raise RuntimeError(
            f"{ego_driver} lap {int(frame['lap'].iloc[0])} driver-ahead result "
            "is not aligned to that lap's telemetry"
        )
    if len(distance) != len(reference):
        raise RuntimeError(
            f"{ego_driver} lap {int(frame['lap'].iloc[0])} distance-to-ahead "
            "is not aligned to that lap's telemetry"
        )
    ref_time = _session_seconds(reference["SessionTime"])
    order = np.argsort(ref_time, kind="mergesort")
    ref_time = ref_time[order]
    ahead = np.asarray(ahead)[order]
    distance = np.asarray(distance, dtype=np.float64)[order]
    position = causal_lookup_index(ref_time, frame["time"].to_numpy(), MAX_AGE_SECONDS)
    identities = unknown_id.copy()
    gaps = unknown_gap.copy()
    for index, sample_at in enumerate(position):
        if sample_at < 0:
            continue
        identity = map_ahead_identity(ahead[sample_at], number_to_code, ego_driver)
        gap = float(distance[sample_at])
        if identity is None or not np.isfinite(gap):
            continue
        identities[index] = identity
        gaps[index] = gap
    return attach_car_ahead(
        frame,
        ahead_cars,
        ahead_id=identities,
        gap_m=gaps,
        max_age_seconds=MAX_AGE_SECONDS,
    )


def _driver_code_map(laps: pd.DataFrame) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for number, code in zip(laps["DriverNumber"], laps["Driver"]):
        key = map_ahead_identity(number, {}, None)
        if key is None:
            continue
        mapping[key] = str(code)
    return mapping


def _session_ahead_cars(session, number_to_code: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Every car's channels, keyed by driver code, for causal lookups."""

    cars: dict[str, pd.DataFrame] = {}
    for number, code in number_to_code.items():
        car = _car_data(session, number)
        if car is None or len(car) == 0:
            continue
        time_s = _session_seconds(car["SessionTime"])
        cars[code] = pd.DataFrame(
            {
                "time": time_s,
                "speed": _numeric(car["Speed"]),
                "throttle": _numeric(car["Throttle"]),
                "brake": _brake_flag(car["Brake"].to_numpy()),
                "rpm": _numeric(car["RPM"]),
                "gear": _numeric(car["nGear"]),
            }
        )
    return cars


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
