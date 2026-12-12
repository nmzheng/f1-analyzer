"""Prepare Monza race telemetry without writing shared or other-circuit files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "monza"
RESULTS = ROOT / "results" / "monza"
CHECKPOINTS = ROOT / "checkpoints" / "monza"
SPLITS = {2022: "train", 2023: "train", 2024: "val", 2025: "test"}
TRACK_LENGTH_M = 5793.0
MAX_AGE_S = 0.5
VERSION = "monza-causal-integrated-gap-v1"
CAR_FIELDS = {"Speed": "speed", "Throttle": "throttle", "Brake": "brake",
              "RPM": "rpm", "nGear": "gear"}
TRAFFIC_FIELDS = ("gap_m", "ahead_speed", "relative_speed", "ahead_throttle",
                  "ahead_brake", "ahead_rpm", "ahead_gear", "ahead_valid", "ahead_id")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ordered_samples(samples: pd.DataFrame) -> pd.DataFrame:
    """Normalize a source stream once, including FastF1's dataframe subclasses."""
    right = pd.DataFrame(samples).copy()
    right["Date"] = pd.to_datetime(right.Date).astype("datetime64[ns]")
    return right.sort_values("Date").drop_duplicates("Date", keep="last")


def backward(query: pd.Series, samples: pd.DataFrame, *, age: float, prepared: bool = False) -> pd.DataFrame:
    """Align past observations. Prepared streams were normalized once up front."""
    left = pd.DataFrame({"Date": pd.to_datetime(query).astype("datetime64[ns]")}).sort_values("Date")
    right = samples if prepared else _ordered_samples(samples)
    return pd.merge_asof(left, right, on="Date", direction="backward",
                         tolerance=pd.Timedelta(seconds=age))


def lap_state(raw: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Integrate speed causally from a known lap start, with bounded gaps.

    Distance is an estimate, not GPS ground truth. Current speed is used
    for the initial partial interval; subsequent intervals use trapezoids.
    A gap over 0.5 s invalidates distance for the rest of this lap.
    """
    raw = raw.loc[raw.Date.between(start, end)].copy()
    if "Source" in raw:
        raw = raw.loc[raw.Source == "car"]
    raw = raw.sort_values("Date").drop_duplicates("Date", keep="last")
    frame = raw[["Date", *CAR_FIELDS]].rename(columns=CAR_FIELDS).reset_index(drop=True)
    for field in CAR_FIELDS.values():
        frame[field] = pd.to_numeric(frame[field], errors="coerce").astype(float)
    frame.loc[~frame.throttle.between(0, 100), "throttle"] = np.nan
    frame.loc[~frame.speed.between(0, 400), "speed"] = np.nan
    frame.loc[~frame.brake.isin([0, 1]), "brake"] = np.nan
    frame.loc[~frame.gear.isin(range(9)), "gear"] = np.nan
    dt = frame.Date.diff().dt.total_seconds().copy()
    if len(frame):
        dt.iloc[0] = (frame.Date.iloc[0] - start).total_seconds()
    speed = frame.speed / 3.6
    increment = (speed + speed.shift().fillna(speed)) * 0.5 * dt
    invalid = (dt > MAX_AGE_S) | increment.isna()
    frame["distance"] = increment.cumsum().mask(invalid.cummax())
    frame["observed_at"] = frame.Date
    return frame


def traffic_at(query: pd.DataFrame, states: dict[str, pd.DataFrame], driver: str, *, prepared: bool = False) -> pd.DataFrame:
    """Select the smallest positive forward track gap at each query time.

    All candidate telemetry and on-track states are backward aligned.
    No race-position ordering or future lap distance normalization is used.
    """
    output = pd.DataFrame(index=query.index)
    for field in TRAFFIC_FIELDS[:-1]:
        output[field] = 0.0
    output["ahead_id"] = ""
    best = np.full(len(query), np.inf)
    for number, state in states.items():
        if number == driver:
            continue
        ahead = backward(query.Date, state, age=MAX_AGE_S, prepared=prepared)
        gap = np.mod(ahead.distance.to_numpy() - query.distance.to_numpy(), TRACK_LENGTH_M)
        valid = (ahead.on_track.eq(True).to_numpy() & query.on_track.eq(True).to_numpy()
                 & np.isfinite(ahead[list(CAR_FIELDS.values())].to_numpy(dtype=float)).all(axis=1)
                 & np.isfinite(gap) & (gap > 0) & (gap < best))
        if "position_observed_at" in ahead:
            valid &= ((query.Date - ahead.position_observed_at).dt.total_seconds()
                      .le(MAX_AGE_S).to_numpy())
        best[valid] = gap[valid]
        output.loc[valid, "gap_m"] = gap[valid]
        for field in CAR_FIELDS.values():
            output.loc[valid, "ahead_" + field] = ahead.loc[valid, field].to_numpy(dtype=float)
        output.loc[valid, "ahead_id"] = number
        output.loc[valid, "ahead_valid"] = 1.0
    output["relative_speed"] = np.where(output.ahead_valid.eq(1),
                                         output.ahead_speed - query.speed, 0.0)
    return output


def prepare_session(session, year: int, *, progress=None) -> tuple[pd.DataFrame, dict]:
    """Convert an already loaded FastF1 session; also usable with test fixtures."""
    if year not in SPLITS:
        raise ValueError("Only the proposed 2022–2025 Monza weekends are supported")
    lap_states: dict[str, list[pd.DataFrame]] = {}
    target_laps = []
    # Session streams are reused for every lap: normalize their clocks once.
    cars = {str(key): _ordered_samples(value) for key, value in session.car_data.items()}
    positions = {}
    for key, value in session.pos_data.items():
        position = pd.DataFrame(value[["Date", "Status"]]).copy()
        position["position_observed_at"] = position.Date
        positions[str(key)] = _ordered_samples(position)
    audit = {"season": year, "split": SPLITS[year], "laps_seen": len(session.laps),
             "eligible_laps": 0, "rows": 0, "valid_traffic_rows": 0}
    for lap_index, (_, lap) in enumerate(session.laps.iterrows()):
        if progress and lap_index % 200 == 0:
            progress("lap telemetry", lap_index, len(session.laps))
        start_time, end_time = lap.LapStartTime, lap.Time
        if pd.isna(start_time) or pd.isna(end_time) or end_time <= start_time:
            continue
        number = str(lap.DriverNumber)
        raw = cars.get(number)
        position = positions.get(number)
        if raw is None or position is None or position.empty:
            continue
        start, end = session.t0_date + start_time, session.t0_date + end_time
        state = lap_state(raw, start, end)
        if state.empty:
            continue
        pos = backward(state.Date, position, age=MAX_AGE_S, prepared=True)
        state["on_track"] = pos.Status.eq("OnTrack").to_numpy()
        state["position_observed_at"] = pos.position_observed_at.to_numpy()
        if pd.notna(lap.PitInTime):
            state.loc[state.Date >= session.t0_date + lap.PitInTime, "on_track"] = False
        if pd.notna(lap.PitOutTime):
            state.loc[state.Date <= session.t0_date + lap.PitOutTime, "on_track"] = False
        lap_states.setdefault(number, []).append(state)
        accurate = pd.notna(lap.IsAccurate) and bool(lap.IsAccurate)
        generated = pd.isna(lap.FastF1Generated) or bool(lap.FastF1Generated)
        if (accurate and not generated and str(lap.TrackStatus) == "1"
                and pd.isna(lap.PitInTime) and pd.isna(lap.PitOutTime)):
            target_laps.append((number, lap.LapNumber, start, end, state))
    states = {key: _ordered_samples(pd.concat(value, ignore_index=True).sort_values("Date"))
              for key, value in lap_states.items()}
    weather = session.weather_data.copy()
    flags = session.track_status.copy()
    for table in (weather, flags):
        table["Date"] = session.t0_date + table.Time
    frames = []
    for lap_index, (number, lap_number, start, end, state) in enumerate(target_laps):
        if progress and lap_index % 100 == 0:
            progress("traffic alignment", lap_index, len(target_laps))
        grid = pd.Series(pd.date_range(state.Date.iloc[0], state.Date.iloc[-1], freq="250ms"))
        frame = backward(grid, state, age=MAX_AGE_S)
        frame["on_track"] = (frame.on_track.eq(True)
                             & (frame.Date - frame.position_observed_at)
                             .dt.total_seconds().le(MAX_AGE_S))
        rain = backward(frame.Date, weather[["Date", "Rainfall"]], age=90)
        # Unknown weather or flag coverage is not treated as dry/green.
        status = backward(frame.Date, flags[["Date", "Status"]], age=86400)
        if not (rain.Rainfall.eq(False).all() and status.Status.eq("1").all()):
            continue
        audit["eligible_laps"] += 1
        # Preserve holes on the grid so windowing rejects spans across them.
        frame.loc[~frame.on_track.eq(True), list(CAR_FIELDS.values())] = np.nan
        traffic = traffic_at(frame, states, number, prepared=True)
        frame = pd.concat([frame, traffic], axis=1)
        frame["weekend"] = f"{year}_monza"
        frame["session"] = "R"
        frame["driver"] = number
        frame["lap"] = int(lap_number)
        frame["time"] = (frame.Date - session.t0_date).dt.total_seconds()
        frame["lap_progress"] = frame.distance / TRACK_LENGTH_M
        frame["split"] = SPLITS[year]
        frames.append(frame)
    if not frames:
        raise ValueError(f"Monza {year}: no usable laps with weather, flags and position coverage")
    table = pd.concat(frames, ignore_index=True)
    audit["rows"] = len(table)
    audit["drivers"] = sorted(table.driver.unique().tolist())
    audit["columns"] = table.columns.tolist()
    audit["valid_traffic_rows"] = int(table.ahead_valid.sum())
    audit["missing_driver_values"] = table[list(CAR_FIELDS.values())].isna().sum().to_dict()
    intervals = [
        delta for state in states.values()
        for delta in state.Date.diff().dt.total_seconds().dropna() if 0 < delta < 1
    ]
    audit["median_raw_dt_s"] = float(np.median(intervals)) if intervals else None
    return table, audit


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--years", nargs="+", type=int, choices=tuple(SPLITS), default=[2023])
    args = parser.parse_args(argv)
    import fastf1

    cache = DATA / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(cache))
    failed = False
    for year in sorted(set(args.years)):
        destination = DATA / f"{year}.csv"
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite {destination}; move the old file first")
        try:
            session = fastf1.get_session(year, "Italian Grand Prix", "R")
            session.load(telemetry=True, weather=True, messages=False)
            print(f"Monza {year}: telemetry loaded; auditing {len(session.laps)} driver-laps", flush=True)
            table, audit = prepare_session(session, year, progress=lambda stage, count, total:
                print(f"Monza {year}: {stage} {count}/{total} laps", flush=True))
            table.to_csv(destination, index=False)
            audit.update(source="FastF1", fastf1_version=fastf1.__version__,
                         preparation_version=VERSION, data_sha256=file_hash(destination),
                         track_length_m=TRACK_LENGTH_M, status="ok")
            write_json(RESULTS / f"audit_{year}.json", audit)
            print(f"Monza {year}: saved {len(table)} rows to {destination}")
        except Exception as exc:
            failed = True
            write_json(RESULTS / f"audit_{year}.json", {"status": "error", "season": year,
                       "error": str(exc), "error_type": type(exc).__name__})
            print(f"Monza {year}: {type(exc).__name__}: {exc}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
