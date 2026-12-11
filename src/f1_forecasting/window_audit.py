"""Window-level audit for one circuit: rejections, car-ahead coverage, baselines.

``manifest.py`` estimates an upper bound on windows from lap durations.
This module builds the real windows with ``windows.build_windows`` for
every train and validation season, for both model variants, and records:

- laps removed by each lap-level filter (incomplete, not green, pit in
  or out, wet), read from the race manifest. Pit and missing-data window
  rejections are therefore zero: those laps never reach windowing.
- kept windows and the count removed by each window-level rejection filter
- how often the car physically ahead is known (``ahead_valid``), per
  telemetry row and per input step of kept traffic-aware windows
- persistence and linear-extrapolation speed MAE on the validation
  windows, for the full forecast and at 0.5 s, 1 s and 2 s

The test season is never loaded: ``laps.load_race_lap_table`` refuses it.

Driver-only windows come from the same lap table with the traffic columns
removed. The car-ahead step only adds columns, so the telemetry rows are
identical for both variants.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.window_audit --circuit Bahrain

Writes results/<circuit>/window_audit.json.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.f1_forecasting.baselines import speed_baselines
from src.f1_forecasting.download import ROOT
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS, POINT_HORIZONS_S, _horizon_index
from src.f1_forecasting.laps import load_race_lap_table, training_seasons
from src.f1_forecasting.manifest import MANIFEST_PATH, SPLITS
from src.f1_forecasting.model import FORECAST_STEPS, SAMPLE_RATE_HZ
from src.f1_forecasting.windows import _AHEAD_ID_COLUMNS, _TRAFFIC_FIELDS, ForecastWindows, build_windows

# Lap-table columns added by the car-ahead step, as windows.py names them.
# Dropping them gives the driver-only table.
TRAFFIC_TABLE_COLUMNS = tuple(name for name, _ in _TRAFFIC_FIELDS) + _AHEAD_ID_COLUMNS

# Manifest lap counts, applied cumulatively in this order (manifest.lap_filters).
_LAP_STAGES = (
    ("incomplete", "laps_total", "laps_complete"),
    ("not_green", "laps_complete", "laps_green"),
    ("pit_in_or_out", "laps_green", "laps_no_pit"),
    ("wet", "laps_no_pit", "usable_laps"),
)


def driver_only_table(traffic_table: pd.DataFrame) -> pd.DataFrame:
    """The same telemetry rows without the car-ahead columns."""

    return traffic_table.drop(columns=[c for c in TRAFFIC_TABLE_COLUMNS if c in traffic_table.columns])


def window_counts(built: ForecastWindows) -> dict:
    kept = int(len(built.targets))
    rejected = {name: int(count) for name, count in built.rejections.items()}
    candidates = kept + sum(rejected.values())
    return {
        "candidates": candidates,
        "kept": kept,
        "rejected": rejected,
        "kept_fraction": kept / candidates if candidates else None,
    }


def lap_filter_counts(manifest: pd.DataFrame, circuit: str, season: int) -> dict:
    """Laps removed by each lap-level filter for one race, from the manifest."""

    rows = manifest[(manifest["circuit"] == circuit) & (manifest["season"] == season)]
    if rows.empty:
        raise ValueError(f"{circuit} {season} is not in {MANIFEST_PATH.name}; run the manifest audit first")
    totals = rows[["laps_total", "laps_complete", "laps_green", "laps_no_pit", "usable_laps"]].sum()
    return {
        "laps_total": int(totals["laps_total"]),
        "removed": {name: int(totals[before] - totals[after]) for name, before, after in _LAP_STAGES},
        "usable_laps": int(totals["usable_laps"]),
    }


def baseline_errors(speed_history: np.ndarray, targets: np.ndarray) -> dict:
    """Persistence and linear-extrapolation MAE in km/h on the given windows."""

    actual = np.asarray(targets, dtype=np.float64)
    forecasts = speed_baselines(speed_history, FORECAST_STEPS, sample_rate_hz=SAMPLE_RATE_HZ)
    out: dict = {"n_windows": int(len(actual))}
    for name, forecast in forecasts.items():
        error = np.abs(forecast - actual)
        out[f"{name}_mae_kmh"] = float(error.mean())
        for seconds in POINT_HORIZONS_S:
            step = _horizon_index(seconds, FORECAST_STEPS, SAMPLE_RATE_HZ)
            out[f"{name}_mae_kmh_{seconds:g}s"] = float(error[:, step].mean())
    return out


def audit_season(traffic_table: pd.DataFrame) -> tuple[dict, ForecastWindows, ForecastWindows]:
    """Window counts for both variants and car-ahead coverage for one race.

    Returns the summary and the driver-only and traffic-aware windows.
    """

    driver_built = build_windows(driver_only_table(traffic_table))
    traffic_built = build_windows(traffic_table)
    valid_steps = traffic_built.inputs[:, :, -1] if len(traffic_built.targets) else np.empty((0, 0))
    return {
        "laps": int(traffic_table.groupby(["driver", "lap"]).ngroups),
        "telemetry_rows": int(len(traffic_table)),
        "ahead_valid_row_fraction": float(traffic_table["ahead_valid"].mean()),
        "ahead_valid_step_fraction_in_kept_windows": float(valid_steps.mean()) if valid_steps.size else None,
        "driver_only": window_counts(driver_built),
        "traffic_aware": window_counts(traffic_built),
    }, driver_built, traffic_built


def audit_circuit(circuit: str) -> dict:
    train_years, val_years = training_seasons()
    report: dict = {
        "circuit": circuit,
        "source": "FastF1 race sessions, cached",
        "train_seasons": list(train_years),
        "val_seasons": list(val_years),
        "test_seasons_loaded": False,
        "seasons": {},
        "validation_baselines": {},
    }
    manifest = pd.read_csv(MANIFEST_PATH)
    for season in train_years + val_years:
        print(f"auditing {circuit} {season} ({SPLITS[season]})", flush=True)
        table, skipped = load_race_lap_table(circuit, season, traffic=True)
        summary, driver_built, traffic_built = audit_season(table)
        lap_filters = lap_filter_counts(manifest, circuit, season)
        if lap_filters["usable_laps"] != summary["laps"]:
            raise ValueError(
                f"{circuit} {season}: manifest has {lap_filters['usable_laps']} usable laps, "
                f"the lap table has {summary['laps']}; rerun the manifest audit"
            )
        summary["split"] = SPLITS[season]
        summary["lap_filters"] = lap_filters
        summary["skipped_drivers"] = skipped
        report["seasons"][str(season)] = summary
        if season in val_years:
            # Paired windows are the traffic-aware ones: both variants are
            # scored on them. Driver-only windows are reported as well.
            report["validation_baselines"][str(season)] = {
                "paired_windows": baseline_errors(traffic_built.inputs[:, :, 0], traffic_built.targets),
                "driver_only_windows": baseline_errors(driver_built.inputs[:, :, 0], driver_built.targets),
            }
    return report


def print_summary(report: dict) -> None:
    print(f"\n{report['circuit']} windows (train and validation seasons; test not loaded)")
    for season, row in report["seasons"].items():
        laps = row["lap_filters"]
        removed = " ".join(f"{k}={v}" for k, v in laps["removed"].items())
        print(f"  {season} {row['split']:<5} laps          kept {laps['usable_laps']:>6} of {laps['laps_total']:>6}  {removed}")
        for variant in ("driver_only", "traffic_aware"):
            counts = row[variant]
            rejected = " ".join(f"{k}={v}" for k, v in counts["rejected"].items())
            print(
                f"  {season} {row['split']:<5} {variant:<13} kept {counts['kept']:>6} "
                f"of {counts['candidates']:>6} ({counts['kept_fraction']:.1%})  {rejected}"
            )
        print(f"  {season} ahead_valid rows {row['ahead_valid_row_fraction']:.1%}")
    for season, blocks in report["validation_baselines"].items():
        paired = blocks["paired_windows"]
        print(
            f"  {season} validation baselines on {paired['n_windows']} paired windows: "
            f"persistence {paired['persistence_mae_kmh']:.2f} km/h, linear {paired['linear_mae_kmh']:.2f} km/h"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", required=True, choices=CANONICAL_CIRCUITS)
    args = parser.parse_args(argv)

    report = audit_circuit(args.circuit)
    out = ROOT / "results" / args.circuit.lower() / "window_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print_summary(report)
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
