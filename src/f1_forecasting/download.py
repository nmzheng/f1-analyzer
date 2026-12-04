"""Download one FastF1 race session and write an observed-data manifest.

Starts with the Monaco Grand Prix race (2024, then 2023). If that load
succeeds, also loads the British Grand Prix race from the same season.
FastF1 caches the session payloads under ``data/cache/``. Those cache files
are not committed. This script does not train a model.

FastF1's ``Session.load`` caches the whole session. The manifest counts are
the laps this script actually sliced: one driver, and at most
``SAMPLE_LAPS`` laps that have a lap time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import fastf1
import pandas as pd
from fastf1._api import base_url, base_url_mirror, headers as fastf1_headers, pages

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "data" / "cache"
MANIFEST_PATH = ROOT / "results" / "fastf1_session_manifest.json"

# Spec: begin with one session and a small number of laps.
SAMPLE_LAPS = 5

TIMESTAMP_COLUMNS = ("Date", "SessionTime", "Time")


def main() -> int:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))

    manifest: dict = {
        "source": "FastF1",
        "fastf1_version": fastf1.__version__,
        "cache_dir": "data/cache",
        "sample_laps_limit": SAMPLE_LAPS,
        "lap_sample_rule": (
            "Choose the driver with the most laps whose LapTime is present. "
            "Break ties by driver code, A to Z. Keep the first "
            f"{SAMPLE_LAPS} of those laps in LapNumber order."
        ),
        "sessions": [],
        "errors": [],
    }

    monaco_year: int | None = None
    for year in (2024, 2023):
        print(f"loading Monaco {year}", flush=True)
        record, error = load_race(
            year,
            "Monaco",
            locations=("Monaco",),
            event_names=("Monaco Grand Prix",),
        )
        if error is not None:
            manifest["errors"].append(error)
            continue
        manifest["sessions"].append(record)
        monaco_year = year
        break

    if monaco_year is None:
        _write_manifest(manifest)
        _print_summary(manifest)
        return 1

    print(f"loading British Grand Prix {monaco_year}", flush=True)
    record, error = load_race(
        monaco_year,
        "British Grand Prix",
        locations=("Silverstone",),
        event_names=("British Grand Prix",),
    )
    if error is not None:
        manifest["errors"].append(error)
    else:
        manifest["sessions"].append(record)

    _write_manifest(manifest)
    _print_summary(manifest)
    return 0


class DownloadFailed(Exception):
    def __init__(self, message: str, detail: dict):
        super().__init__(message)
        self.detail = detail


def load_race(
    year: int,
    label: str,
    *,
    locations: tuple[str, ...],
    event_names: tuple[str, ...],
) -> tuple[dict | None, dict | None]:
    try:
        return _fetch_race(year, locations, event_names), None
    except DownloadFailed as exc:
        return None, {
            "season": year,
            "event_query": label,
            "error_type": type(exc).__name__,
            "error": str(exc),
            **exc.detail,
        }
    except Exception as exc:
        return None, {
            "season": year,
            "event_query": label,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }


def _fetch_race(
    year: int,
    locations: tuple[str, ...],
    event_names: tuple[str, ...],
) -> dict:
    event_row = _find_event(year, locations, event_names)
    round_number = int(event_row["RoundNumber"])
    session = fastf1.get_session(year, round_number, "R")
    warnings = _load_session(session)
    try:
        laps = session.laps
    except Exception as exc:
        raise DownloadFailed(
            f"{type(exc).__name__}: {exc}",
            {
                "fastf1_warnings": warnings,
                "f1_username_set": bool(os.environ.get("F1_USERNAME")),
                "f1_password_set": bool(os.environ.get("F1_PASSWORD")),
                "livetiming_requests": _probe_livetiming(session),
            },
        ) from exc

    driver, driver_number, sample = _select_laps(laps)
    telemetry = sample.get_car_data()
    weather = session.weather_data
    track_status = session.track_status

    record = {
        "season": _season(session),
        "event_name": _text(session.event, "EventName"),
        "official_event_name": _text(session.event, "OfficialEventName"),
        "circuit": _text(session.event, "Location"),
        "country": _text(session.event, "Country"),
        "round_number": _optional_int(session.event, "RoundNumber"),
        "session": session.name,
        "driver": driver,
        "driver_number": driver_number,
        "laps_returned": int(len(sample)),
        "lap_numbers": [int(number) for number in sample["LapNumber"].tolist()],
        "telemetry_channels": [str(column) for column in telemetry.columns],
        "telemetry_row_count": int(len(telemetry)),
        "weather_present": bool(len(weather) > 0),
        "weather_row_count": int(len(weather)),
        "weather_columns": [str(column) for column in weather.columns],
        "track_status_present": bool(len(track_status) > 0),
        "track_status_row_count": int(len(track_status)),
        "track_status_columns": [str(column) for column in track_status.columns],
    }
    record.update(_timestamp_gaps(telemetry))
    if "FastF1Generated" in sample.columns:
        record["fastf1_generated_laps_in_sample"] = int(
            sample["FastF1Generated"].fillna(False).astype(bool).sum()
        )
    return {key: value for key, value in record.items() if value is not None}


def _load_session(session) -> list[str]:
    captured: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                captured.append(record.getMessage())

    handler = _Capture()
    logging.getLogger("fastf1").addHandler(handler)
    try:
        session.load(laps=True, telemetry=True, weather=True, messages=False)
    finally:
        logging.getLogger("fastf1").removeHandler(handler)
    return list(dict.fromkeys(captured))


def _probe_livetiming(session) -> list[dict]:
    """Record the HTTP status FastF1 gets for this session's info page.

    Uses the same primary host and mirror FastF1 already requests. Status,
    content type, and size only; the body is not stored.
    """
    page = pages["session_info"]
    observed = []
    for root in (base_url, base_url_mirror):
        url = root + session.api_path + page
        try:
            response = fastf1.Cache.requests_get(
                url, headers=fastf1_headers, timeout=60
            )
        except Exception as exc:
            observed.append(
                {
                    "host": root.split("/")[2],
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            continue
        observed.append(
            {
                "host": response.url.split("/")[2],
                "status": int(response.status_code),
                "content_type": response.headers.get("content-type"),
                "bytes": int(len(response.content)),
            }
        )
    return observed


def _find_event(
    year: int,
    locations: tuple[str, ...],
    event_names: tuple[str, ...],
) -> pd.Series:
    schedule = fastf1.get_event_schedule(year, include_testing=False)
    location = schedule["Location"].astype(str).str.casefold()
    event_name = schedule["EventName"].astype(str).str.casefold()
    mask = pd.Series(False, index=schedule.index)
    for place in locations:
        mask = mask | location.eq(place.casefold())
    for name in event_names:
        mask = mask | event_name.eq(name.casefold())
    matches = schedule.loc[mask]
    if len(matches) != 1:
        seen = (
            schedule.loc[:, ["RoundNumber", "EventName", "Location"]]
            .astype(str)
            .to_dict(orient="records")
        )
        raise LookupError(
            f"expected 1 event for locations={list(locations)} "
            f"names={list(event_names)}, found {len(matches)}. "
            f"schedule={seen}"
        )
    return matches.iloc[0]


def _select_laps(laps: pd.DataFrame) -> tuple[str, str, pd.DataFrame]:
    required = ("Driver", "DriverNumber", "LapNumber", "LapTime")
    missing = [column for column in required if column not in laps.columns]
    if missing:
        raise RuntimeError(
            f"laps missing columns {missing}; columns={list(laps.columns)}"
        )
    completed = laps.loc[laps["LapTime"].notna()]
    if completed.empty:
        raise RuntimeError(f"no laps with a LapTime; lap rows={len(laps)}")

    counts = completed.groupby("Driver", sort=False).size()
    most = int(counts.max())
    candidates = sorted(
        str(driver) for driver, count in counts.items() if int(count) == most
    )
    driver = candidates[0]
    sample = (
        completed.pick_drivers(driver)
        .sort_values("LapNumber")
        .head(SAMPLE_LAPS)
    )
    if sample.empty:
        raise RuntimeError(f"driver {driver} had completed laps but the slice was empty")
    driver_number = str(sample["DriverNumber"].iloc[0])
    return driver, driver_number, sample


def _timestamp_gaps(telemetry: pd.DataFrame) -> dict:
    column = next(
        (name for name in TIMESTAMP_COLUMNS if name in telemetry.columns),
        None,
    )
    if column is None:
        return {
            "timestamp_gap_note": (
                "no Date, SessionTime, or Time column; "
                f"columns={list(telemetry.columns)}"
            )
        }
    stamps = telemetry[column].dropna()
    if len(stamps) < 2:
        return {
            "timestamp_column": column,
            "timestamp_gap_note": "fewer than 2 timestamps",
        }
    sorted_stamps = stamps.sort_values()
    was_sorted = not stamps.reset_index(drop=True).equals(
        sorted_stamps.reset_index(drop=True)
    )
    seconds = sorted_stamps.diff().dt.total_seconds().dropna()
    if seconds.empty:
        return {
            "timestamp_column": column,
            "timestamp_gap_note": "timestamp diffs were empty",
        }
    finite = seconds[seconds.notna() & seconds.map(lambda value: abs(value) != float("inf"))]
    if finite.empty:
        return {
            "timestamp_column": column,
            "timestamp_gap_note": "timestamp diffs were not finite",
        }
    result = {
        "timestamp_column": column,
        "min_timestamp_gap_seconds": float(finite.min()),
        "max_timestamp_gap_seconds": float(finite.max()),
    }
    if was_sorted:
        result["timestamp_sorted_before_gap"] = True
    return result


def _season(session) -> int | None:
    year = getattr(session.event, "year", None)
    if year is None or pd.isna(year):
        return None
    return int(year)


def _text(event: pd.Series, key: str) -> str | None:
    if key not in event.index or pd.isna(event[key]):
        return None
    return str(event[key])


def _optional_int(event: pd.Series, key: str) -> int | None:
    if key not in event.index or pd.isna(event[key]):
        return None
    return int(event[key])


def _write_manifest(manifest: dict) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )


def _print_summary(manifest: dict) -> None:
    print(f"manifest: {MANIFEST_PATH}", flush=True)
    for session in manifest["sessions"]:
        print(
            "session "
            f"season={session.get('season')} "
            f"event={session.get('event_name')} "
            f"circuit={session.get('circuit')} "
            f"session={session.get('session')} "
            f"driver={session.get('driver')} "
            f"laps_returned={session.get('laps_returned')} "
            f"telemetry_rows={session.get('telemetry_row_count')} "
            f"min_gap={session.get('min_timestamp_gap_seconds')} "
            f"max_gap={session.get('max_timestamp_gap_seconds')} "
            f"weather_present={session.get('weather_present')}",
            flush=True,
        )
    for error in manifest["errors"]:
        print(
            "error "
            f"season={error.get('season')} "
            f"query={error.get('event_query')} "
            f"{error.get('error_type')}: {error.get('error')}",
            flush=True,
        )
        for request in error.get("livetiming_requests") or []:
            print(
                "  request "
                f"host={request.get('host')} "
                f"status={request.get('status')} "
                f"bytes={request.get('bytes')} "
                f"content_type={request.get('content_type')} "
                f"error={request.get('error_type')}",
                flush=True,
            )


if __name__ == "__main__":
    sys.exit(main())
