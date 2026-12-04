"""Race-data audit (spec section 5): one manifest row per (season, circuit, driver).

``download.py`` checks that a single race loads. This module audits every
candidate race for all four circuits. For each driver it records:

- laps surviving each filter, cumulatively: complete lap -> green flag
  (track-status coverage) -> no pit entry or exit -> dry
- usable duration and an estimated forecasting-window count
- telemetry channels, timestamp spacing and missing-data rates
- weather coverage
- the weekend's train / validation / test assignment

Races that fail to load get a row with ``status=error`` so gaps stay
visible. Car-ahead (traffic) coverage is not audited here; it depends on
how the preprocessing step identifies the car physically ahead.

Race sessions only. Whole weekends are assigned to a split by season
before any windowing.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.manifest --circuits Monza --seasons 2023   # pilot
    .venv/bin/python -m src.f1_forecasting.manifest                                   # everything

Re-running for a subset replaces only those rows in
``results/race_manifest.csv``, so each member can audit their own circuit
and commit the merged file.
"""

from __future__ import annotations

import argparse
import sys

import fastf1
import numpy as np
import pandas as pd

from src.f1_forecasting.download import CACHE_DIR, ROOT, _find_event, _load_session
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS
from src.f1_forecasting.model import FORECAST_STEPS, INPUT_STEPS, SAMPLE_RATE_HZ
from src.f1_forecasting.windows import STRIDE_SECONDS

MANIFEST_PATH = ROOT / "results" / "race_manifest.csv"

SESSION = "R"

# How each canonical circuit appears in the FastF1 event schedule.
CIRCUIT_EVENTS: dict[str, dict[str, tuple[str, ...]]] = {
    "Monza": {"locations": ("Monza",), "event_names": ("Italian Grand Prix",)},
    "Monaco": {"locations": ("Monaco",), "event_names": ("Monaco Grand Prix",)},
    "Silverstone": {"locations": ("Silverstone",), "event_names": ("British Grand Prix",)},
    "Bahrain": {"locations": ("Sakhir",), "event_names": ("Bahrain Grand Prix",)},
}

# PROPOSED split, not yet agreed: the spec says to choose years after the
# availability audit. Whole weekends go to one split by season. Never swap
# a test weekend after seeing results.
SPLITS: dict[int, str] = {2022: "train", 2023: "train", 2024: "val", 2025: "test"}

CHANNELS = ("Speed", "RPM", "Throttle", "Brake", "nGear")
GREEN_STATUS = "1"
MAX_READING_AGE_S = 0.5      # gaps longer than this get rejected at windowing time
WEATHER_LOOKBACK_S = 90.0    # weather is sampled about once a minute

KEY_COLS = ["season", "circuit", "driver"]


def weekend_id(season: int, circuit: str) -> str:
    return f"{season}_{circuit.lower()}"


def lap_filters(laps: pd.DataFrame, weather: pd.DataFrame | None, green_status: str = GREEN_STATUS) -> pd.DataFrame:
    """Return per-lap boolean filters, applied cumulatively in this order.

    complete: lap has a start and end time
    green:    whole lap under green flag (TrackStatus is exactly the green code)
    no_pit:   not an in-lap or out-lap
    dry:      no rainfall reported during the lap (rainfall flag != wet track)
    """
    out = pd.DataFrame(index=laps.index)
    out["complete"] = laps["LapStartTime"].notna() & laps["Time"].notna()
    out["green"] = out["complete"] & (laps["TrackStatus"].astype(str) == green_status)
    out["no_pit"] = out["green"] & laps["PitInTime"].isna() & laps["PitOutTime"].isna()

    rain = np.zeros(len(laps), dtype=bool)
    has_weather = np.zeros(len(laps), dtype=bool)
    if weather is not None and len(weather):
        w_time = weather["Time"].dt.total_seconds().to_numpy()
        w_rain = weather["Rainfall"].astype(bool).to_numpy()
        starts = laps["LapStartTime"].dt.total_seconds().to_numpy()
        ends = laps["Time"].dt.total_seconds().to_numpy()
        for i, (s, e) in enumerate(zip(starts, ends)):
            if np.isnan(s) or np.isnan(e):
                continue
            sel = (w_time >= s - WEATHER_LOOKBACK_S) & (w_time <= e)
            has_weather[i] = sel.any()
            rain[i] = w_rain[sel].any()
    out["dry"] = out["no_pit"] & ~rain
    out["has_weather"] = has_weather
    return out


def candidate_windows(lap_durations_s) -> int:
    """Upper bound on forecasting windows for these laps.

    Mirrors the cutoff placement in ``windows.build_windows`` (4 Hz grid,
    cutoffs from ``INPUT_STEPS - 1`` to ``n_grid - 1 - FORECAST_STEPS``,
    one stride apart) before its gap, pit, missing and traffic rejections.
    """
    stride_steps = int(round(STRIDE_SECONDS * SAMPLE_RATE_HZ))
    total = 0
    for dur in lap_durations_s:
        if not np.isfinite(dur) or dur <= 0:
            continue
        n_grid = int(round(dur * SAMPLE_RATE_HZ)) + 1
        last_cutoff = n_grid - 1 - FORECAST_STEPS
        first_cutoff = INPUT_STEPS - 1
        if last_cutoff >= first_cutoff:
            total += (last_cutoff - first_cutoff) // stride_steps + 1
    return total


def telemetry_stats(car_data: pd.DataFrame | None, laps: pd.DataFrame, channels=CHANNELS) -> dict:
    """Cadence and missingness of car telemetry restricted to the given laps."""
    stats: dict = {"n_samples": 0}
    if car_data is None or len(car_data) == 0 or len(laps) == 0:
        for ch in channels:
            stats[f"has_{ch}"] = False
            stats[f"missing_frac_{ch}"] = np.nan
        return stats

    t = car_data["SessionTime"].dt.total_seconds().to_numpy()
    in_laps = np.zeros(len(t), dtype=bool)
    dts, long_gap_time = [], 0.0
    for s, e in zip(laps["LapStartTime"].dt.total_seconds(), laps["Time"].dt.total_seconds()):
        m = (t >= s) & (t <= e)
        in_laps |= m
        lap_t = np.sort(t[m])
        if len(lap_t) > 1:
            d = np.diff(lap_t)
            dts.append(d)
            long_gap_time += d[d > MAX_READING_AGE_S].sum()

    sub = car_data.loc[in_laps]
    stats["n_samples"] = int(len(sub))
    for ch in channels:
        stats[f"has_{ch}"] = ch in sub.columns
        stats[f"missing_frac_{ch}"] = float(sub[ch].isna().mean()) if ch in sub.columns and len(sub) else np.nan
    if dts:
        d = np.concatenate(dts)
        stats["median_dt_s"] = float(np.median(d))
        stats["p95_dt_s"] = float(np.percentile(d, 95))
        stats["max_gap_s"] = float(d.max())
        stats["long_gap_time_s"] = float(long_gap_time)
    return stats


def missing_parts(session) -> list[str]:
    """FastF1 logs (not raises) when parts of a session fail to download,
    so check each part the audit needs explicitly."""
    missing = []
    for name in ("laps", "car_data", "pos_data", "weather_data"):
        try:
            value = getattr(session, name)
            if value is None or len(value) == 0:
                missing.append(name)
        except Exception:
            missing.append(name)
    if "laps" not in missing and session.laps["LapStartTime"].isna().all():
        missing.append("lap_timing")
    return missing


def session_rows(session, circuit: str, season: int) -> list[dict]:
    base = {
        "season": season,
        "circuit": circuit,
        "event": str(session.event["EventName"]),
        "round_number": int(session.event["RoundNumber"]),
        "session": SESSION,
        "weekend_id": weekend_id(season, circuit),
        "split": SPLITS[season],
        "status": "ok",
    }
    weather = session.weather_data
    laps_all = session.laps
    rows = []
    for drv_num in session.drivers:
        laps = laps_all[laps_all["DriverNumber"] == drv_num]
        if len(laps) == 0:
            continue
        f = lap_filters(laps, weather)
        usable = laps[f["dry"]]
        dur = (usable["Time"] - usable["LapStartTime"]).dt.total_seconds()
        row = dict(base)
        row.update({
            "driver": str(laps["Driver"].iloc[0]),
            "driver_number": str(drv_num),
            "team": str(laps["Team"].iloc[0]),
            "laps_total": int(len(laps)),
            "laps_complete": int(f["complete"].sum()),
            "laps_green": int(f["green"].sum()),
            "laps_no_pit": int(f["no_pit"].sum()),
            "usable_laps": int(f["dry"].sum()),
            "usable_duration_s": float(dur.sum()),
            "candidate_windows_est": candidate_windows(dur.to_numpy()),
            "weather_coverage": float(f.loc[f["dry"], "has_weather"].mean()) if f["dry"].any() else np.nan,
            "rainfall_any": bool((f["no_pit"] & ~f["dry"]).any()),
            "track_temp_mean": float(weather["TrackTemp"].mean()),
            "air_temp_mean": float(weather["AirTemp"].mean()),
        })
        row.update(telemetry_stats(session.car_data.get(drv_num), usable))
        rows.append(row)
    return rows


def error_row(circuit: str, season: int, err: str) -> dict:
    return {
        "season": season, "circuit": circuit, "session": SESSION, "driver": "",
        "weekend_id": weekend_id(season, circuit), "split": SPLITS[season],
        "status": "error", "error": err[:300],
    }


def audit_race(circuit: str, season: int) -> list[dict]:
    try:
        event = _find_event(season, **CIRCUIT_EVENTS[circuit])
        session = fastf1.get_session(season, int(event["RoundNumber"]), SESSION)
        warnings = _load_session(session)
    except Exception as exc:
        return [error_row(circuit, season, f"{type(exc).__name__}: {exc}")]
    missing = missing_parts(session)
    if missing:
        hint = ""
        if any("authenticate" in w for w in warnings):
            hint = " FastF1 needs an F1 TV account: set F1_USERNAME and F1_PASSWORD (see README)."
        return [error_row(circuit, season, f"missing {', '.join(missing)}.{hint}")]
    return session_rows(session, circuit, season)


def merge_manifest(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """Replace rows for any (season, circuit) present in ``new``."""
    if existing.empty:
        return new.reset_index(drop=True)
    touched = new[["season", "circuit"]].drop_duplicates()
    flag = existing.merge(touched, on=["season", "circuit"], how="left", indicator=True)["_merge"]
    keep = existing[(flag == "left_only").to_numpy()]
    out = pd.concat([keep, new], ignore_index=True)
    return out.sort_values(KEY_COLS, kind="stable").reset_index(drop=True)


def check_splits(manifest: pd.DataFrame) -> None:
    """Every weekend must belong to exactly one split."""
    per_weekend = manifest.groupby("weekend_id")["split"].nunique()
    bad = per_weekend[per_weekend > 1]
    if len(bad):
        raise ValueError(f"Weekends assigned to more than one split: {list(bad.index)}")


def print_summary(manifest: pd.DataFrame) -> None:
    ok = manifest[manifest["status"] == "ok"]
    if ok.empty:
        print("No races loaded.")
    else:
        cols = ["laps_total", "laps_complete", "laps_green", "laps_no_pit", "usable_laps",
                "usable_duration_s", "candidate_windows_est"]
        summary = ok.groupby(["circuit", "season", "split"])[cols].sum()
        summary["usable_hours"] = (summary.pop("usable_duration_s") / 3600).round(2)
        print("\nLaps remaining after each filter (cumulative):")
        print(summary.to_string())
    errs = manifest[manifest["status"] == "error"]
    if len(errs):
        print(f"\n{len(errs)} race(s) failed to load:")
        print(errs[["circuit", "season", "error"]].to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuits", nargs="+", choices=CANONICAL_CIRCUITS, default=list(CANONICAL_CIRCUITS))
    parser.add_argument("--seasons", nargs="+", type=int, choices=sorted(SPLITS), default=sorted(SPLITS))
    args = parser.parse_args(argv)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.configure(cache_dir=str(CACHE_DIR))
    fastf1.set_log_level("WARNING")

    rows = []
    for circuit in args.circuits:
        for season in args.seasons:
            print(f"auditing {circuit} {season} race", flush=True)
            rows.extend(audit_race(circuit, season))

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing = pd.read_csv(MANIFEST_PATH) if MANIFEST_PATH.exists() else pd.DataFrame()
    manifest = merge_manifest(existing, pd.DataFrame(rows))
    check_splits(manifest)
    manifest.to_csv(MANIFEST_PATH, index=False)
    print_summary(manifest)
    print(f"\nWrote {len(manifest)} rows to {MANIFEST_PATH.relative_to(ROOT)}")
    return 0 if (manifest["status"] == "ok").any() else 1


if __name__ == "__main__":
    sys.exit(main())
