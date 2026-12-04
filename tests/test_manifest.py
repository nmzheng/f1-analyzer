"""Checks for the race-data manifest logic. No network access needed."""

import pandas as pd
import pytest

from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS
from src.f1_forecasting.manifest import (
    CIRCUIT_EVENTS,
    SPLITS,
    candidate_windows,
    check_splits,
    lap_filters,
    merge_manifest,
    telemetry_stats,
)


def td(seconds):
    return pd.to_timedelta(seconds, unit="s")


def make_laps():
    # lap 0 clean, 1 yellow flag, 2 pit in, 3 incomplete, 4 clean but raining
    return pd.DataFrame({
        "LapStartTime": [td(0), td(90), td(180), pd.NaT, td(400)],
        "Time": [td(90), td(180), td(270), td(360), td(490)],
        "TrackStatus": ["1", "12", "1", "1", "1"],
        "PitInTime": [pd.NaT, pd.NaT, td(265), pd.NaT, pd.NaT],
        "PitOutTime": [pd.NaT] * 5,
    })


def make_weather():
    return pd.DataFrame({
        "Time": [td(30), td(150), td(250), td(450)],
        "Rainfall": [False, False, False, True],
    })


def test_lap_filters_are_cumulative():
    f = lap_filters(make_laps(), make_weather())
    assert f["complete"].tolist() == [True, True, True, False, True]
    assert f["green"].tolist() == [True, False, True, False, True]
    assert f["no_pit"].tolist() == [True, False, False, False, True]
    assert f["dry"].tolist() == [True, False, False, False, False]


def test_lap_filters_without_weather_assume_dry():
    f = lap_filters(make_laps(), None)
    assert f["dry"].tolist() == f["no_pit"].tolist()
    assert not f["has_weather"].any()


def test_telemetry_stats_cadence_and_gaps():
    laps = make_laps().iloc[[0]]
    times = [0.0, 0.25, 0.5, 1.5, 1.75]  # one 1.0 s gap
    car = pd.DataFrame({
        "SessionTime": td(times),
        "Speed": [100, 101, None, 103, 104],
        "RPM": [1] * 5, "Throttle": [1] * 5, "Brake": [False] * 5, "nGear": [7] * 5,
    })
    s = telemetry_stats(car, laps)
    assert s["n_samples"] == 5
    assert s["missing_frac_Speed"] == pytest.approx(0.2)
    assert s["median_dt_s"] == pytest.approx(0.25)
    assert s["max_gap_s"] == pytest.approx(1.0)
    assert s["long_gap_time_s"] == pytest.approx(1.0)


def test_candidate_windows_match_window_builder_geometry():
    # 40 input + 8 forecast steps at 4 Hz need 47 intervals = 11.75 s
    assert candidate_windows([11.5]) == 0
    assert candidate_windows([11.75]) == 1
    assert candidate_windows([12.75]) == 2       # one more 1 s stride
    assert candidate_windows([80.0, float("nan"), 11.75]) == 69 + 1


def test_every_canonical_circuit_has_an_event_mapping():
    assert set(CIRCUIT_EVENTS) == set(CANONICAL_CIRCUITS)


def test_splits_are_disjoint_and_chronological():
    train = [y for y, s in SPLITS.items() if s == "train"]
    val = [y for y, s in SPLITS.items() if s == "val"]
    test = [y for y, s in SPLITS.items() if s == "test"]
    assert train and val and test
    assert max(train) < min(val) <= max(val) < min(test)


def test_check_splits_rejects_weekend_in_two_splits():
    bad = pd.DataFrame({"weekend_id": ["2023_monza", "2023_monza"], "split": ["train", "val"]})
    with pytest.raises(ValueError):
        check_splits(bad)


def test_merge_manifest_replaces_only_touched_races():
    old = pd.DataFrame({
        "season": [2023, 2023], "circuit": ["Monza", "Monaco"],
        "driver": ["VER", "VER"], "usable_laps": [10, 20],
    })
    new = pd.DataFrame({"season": [2023], "circuit": ["Monza"], "driver": ["VER"], "usable_laps": [50]})
    merged = merge_manifest(old, new)
    assert len(merged) == 2
    assert merged.set_index("circuit").loc["Monza", "usable_laps"] == 50
    assert merged.set_index("circuit").loc["Monaco", "usable_laps"] == 20
