"""Window audit, alignment check, replay files and the demo app.

No FastF1 session is loaded. Lap tables are synthetic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.f1_forecasting.evaluate import evaluate_run, export_metrics, load_predictions, synthetic_silverstone_demo
from src.f1_forecasting.model import FORECAST_STEPS, INPUT_STEPS, TRAFFIC_AWARE
from src.f1_forecasting.plot_windows import lap_candidates, pick_lap, plot_lap, verify_alignment
from src.f1_forecasting.replay import (
    describe_replay,
    lap_windows,
    load_matrix_rows,
    load_replay,
    matrix_table,
    replay_catalog,
    save_replay,
    synthetic_replay,
    window_errors,
)
from src.f1_forecasting.train import synthetic_smoke_laps
from src.f1_forecasting.window_audit import (
    audit_season,
    baseline_errors,
    driver_only_table,
    lap_filter_counts,
)


def _irregular_lap(gap_at: float | None = None) -> pd.DataFrame:
    """60 s of readings every 0.24 s, optionally with a 0.8 s hole."""

    time = np.arange(0, 60, 0.24) + 1000.0
    if gap_at is not None:
        time = time[(time < 1000.0 + gap_at) | (time > 1000.0 + gap_at + 0.8)]
    n = len(time)
    speed = 150 + 50 * np.sin(time / 5.0)
    return pd.DataFrame(
        {
            "weekend": "w", "session": "R", "driver": "AAA", "lap": 3, "time": time,
            "speed": speed, "throttle": np.linspace(0, 100, n), "brake": (np.arange(n) % 7 == 0).astype(float),
            "rpm": 9000 + speed, "gear": np.full(n, 6.0), "lap_progress": (time - time[0]) / 60.0,
        }
    )


# ------------------------------------------------------------ window audit

def test_lap_filter_counts_follow_the_manifest_stages():
    manifest = pd.DataFrame(
        {
            "circuit": ["Bahrain", "Bahrain", "Monza"],
            "season": [2024, 2024, 2024],
            "laps_total": [57, 57, 53],
            "laps_complete": [57, 56, 53],
            "laps_green": [50, 49, 53],
            "laps_no_pit": [48, 46, 51],
            "usable_laps": [48, 46, 51],
        }
    )
    out = lap_filter_counts(manifest, "Bahrain", 2024)
    assert out == {
        "laps_total": 114,
        "removed": {"incomplete": 1, "not_green": 14, "pit_in_or_out": 5, "wet": 0},
        "usable_laps": 94,
    }
    with pytest.raises(ValueError, match="not in"):
        lap_filter_counts(manifest, "Bahrain", 2023)


def test_baseline_errors_on_a_ramp():
    history = np.tile(np.arange(INPUT_STEPS, dtype=float), (3, 1))  # +1 km/h per step
    future = history[:, -1:] + np.arange(1, FORECAST_STEPS + 1)
    out = baseline_errors(history, future)
    assert out["linear_mae_kmh"] == pytest.approx(0.0, abs=1e-9)
    assert out["persistence_mae_kmh"] == pytest.approx(4.5)
    assert out["persistence_mae_kmh_0.5s"] == pytest.approx(2.0)
    assert out["persistence_mae_kmh_2s"] == pytest.approx(8.0)


def test_audit_season_counts_both_variants_on_the_same_rows():
    table = synthetic_smoke_laps(TRAFFIC_AWARE)
    table["ahead_id"] = "BBB"
    assert "gap_m" not in driver_only_table(table).columns
    summary, driver_built, traffic_built = audit_season(table)
    assert summary["driver_only"]["kept"] == summary["traffic_aware"]["kept"] == 87
    assert summary["driver_only"]["kept_fraction"] == 1.0
    assert summary["ahead_valid_row_fraction"] == 1.0
    np.testing.assert_array_equal(driver_built.targets, traffic_built.targets)


# --------------------------------------------------------- alignment check

def test_alignment_check_agrees_with_build_windows_on_irregular_readings():
    out = verify_alignment(_irregular_lap())
    assert out["windows_checked"] > 0
    assert out["max_abs_difference"] == 0.0
    assert out["build_windows_rejections"]["gap"] == 0


def test_alignment_check_counts_gap_rejections():
    out = verify_alignment(_irregular_lap(gap_at=30.0))
    assert out["independent_gap_rejections"] == out["build_windows_rejections"]["gap"] > 0


def test_candidates_mark_a_stale_grid_point():
    lap = _irregular_lap(gap_at=30.0)
    c = lap_candidates(lap["time"].to_numpy())
    assert (~c["fresh"]).any()
    assert c["span_fresh"].any() and (~c["span_fresh"]).any()


def test_plot_lap_picks_a_lap_with_both_window_kinds(tmp_path):
    lap = _irregular_lap(gap_at=30.0)
    assert pick_lap(lap) == ("AAA", 3)
    info = plot_lap(lap, "AAA", 3, "synthetic", tmp_path / "w.png")
    assert [e["kind"] for e in info["examples"]] == ["kept", "rejected for a gap"]
    assert (tmp_path / "w.png").stat().st_size > 0


# ------------------------------------------------------------ replay files

def test_replay_round_trip_and_evaluate_reads_it(tmp_path):
    path = synthetic_replay(tmp_path / "fixture.npz")
    replay = load_replay(path)
    assert replay["data"] == "synthetic" and replay["split"] == "val"
    assert "synthetic" in describe_replay(replay)
    n = len(replay["y_true"])
    assert replay["y_true"].shape == (n, FORECAST_STEPS)
    np.testing.assert_allclose(replay["persistence"], np.repeat(replay["speed_history"][:, -1:], FORECAST_STEPS, axis=1))

    # The replay file is a superset of the evaluate contract.
    tables = evaluate_run(**load_predictions(path))
    full = [row for row in tables.by_session if row["horizon"] == "full" and row["variant"] == "driver-only"][0]
    assert full["mae"] == pytest.approx(np.mean(np.abs(replay["y_pred"] - replay["y_true"])))


def test_lap_windows_are_in_cutoff_order(tmp_path):
    replay = load_replay(synthetic_replay(tmp_path / "fixture.npz"))
    positions = lap_windows(replay, weekend="synthetic-weekend", driver="BBB", lap=6)
    cutoffs = replay["cutoff_time"][positions]
    assert len(positions) > 1 and np.all(np.diff(cutoffs) > 0)
    assert set(replay["driver"][positions]) == {"BBB"}
    errors = window_errors(replay, int(positions[0]))
    assert set(errors) == {"driver-only", "traffic-aware", "persistence", "linear"}


def test_save_replay_rejects_bad_inputs(tmp_path):
    good = dict(
        y_true=np.zeros((2, 8)), y_pred=np.zeros((2, 8)), speed_history=np.zeros((2, 40)),
        weekend=["w", "w"], session=["R", "R"], driver=["A", "A"], lap=[1, 1], cutoff_time=[1.0, 2.0],
        run_id="r", training_circuit="Bahrain", test_circuit="Monza", seed=0, split="val", data="recorded",
    )
    save_replay(tmp_path / "ok.npz", **good)
    for change in ({"split": "holdout"}, {"data": "real"}, {"test_circuit": "Imola"},
                   {"y_pred": np.zeros((2, 7))}, {"lap": [1]}, {"y_true": np.full((2, 8), np.nan)}):
        with pytest.raises(ValueError):
            save_replay(tmp_path / "bad.npz", **{**good, **change})


def test_replay_catalog_skips_other_npz_files_and_names_the_race(tmp_path):
    synthetic_replay(tmp_path / "a.npz")
    np.savez(tmp_path / "b.npz", y_true=np.zeros(3))
    catalog = replay_catalog(tmp_path)
    assert [Path(e["path"]).name for e in catalog] == ["a.npz"]
    entry = catalog[0]
    full = load_replay(tmp_path / "a.npz")
    assert entry["weekends"] == ["synthetic-weekend"] and entry["n_windows"] == len(full["y_true"])
    # The catalog entry and the loaded file give the same label, and it names the race.
    assert describe_replay(entry) == describe_replay(full)
    assert "synthetic-weekend" in describe_replay(entry)


# ----------------------------------------------------------------- matrices

def test_matrix_table_places_cells_and_refuses_duplicates(tmp_path):
    export_metrics(synthetic_silverstone_demo(), tmp_path / "silverstone")
    rows = load_matrix_rows(tmp_path)
    table, _ = matrix_table(rows, "driver-only")
    assert table.loc["Silverstone", "Silverstone"] == pytest.approx(9.0)
    assert table.loc["Silverstone", "Monaco"] == pytest.approx(19.0)
    assert np.isnan(table.loc["Bahrain", "Bahrain"])
    improvement, _ = matrix_table(rows, "improvement (driver-only minus traffic-aware)")
    assert improvement.loc["Silverstone", "Monaco"] == pytest.approx(10.0)

    export_metrics(synthetic_silverstone_demo(), tmp_path / "copy")
    with pytest.raises(ValueError, match="more than one value"):
        matrix_table(load_matrix_rows(tmp_path), "driver-only")


# --------------------------------------------------------------------- app

def test_demo_app_renders_both_views_on_the_fixture(tmp_path):
    testing = pytest.importorskip("streamlit.testing.v1")
    synthetic_replay(tmp_path / "demo" / "fixture.npz")
    export_metrics(synthetic_silverstone_demo(), tmp_path / "results" / "silverstone")

    at = testing.AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=60)
    at.run()
    at.sidebar.text_input[0].set_value(str(tmp_path / "demo"))
    at.sidebar.text_input[1].set_value(str(tmp_path / "results"))
    at.run()
    assert not at.exception
    assert any("Synthetic fixture" in w.value for w in at.warning)

    at.sidebar.radio[0].set_value("4 by 4 comparison").run()
    assert not at.exception
    assert any("synthetic run" in w.value for w in at.warning)
    assert len(at.dataframe) >= 1


# ------------------------------------------------------- car-ahead check

def _traffic_lap():
    from src.f1_forecasting.traffic import attach_car_ahead

    ego = _irregular_lap()
    t = ego["time"].to_numpy()
    raw = {
        "BBB": {
            "time": t.copy(),
            "speed": ego["speed"].to_numpy() - 5.0,
            "throttle": np.full(len(t), 60.0),
            "brake": (np.arange(len(t)) % 5 == 0).astype(float),
            "rpm": np.full(len(t), 10500.0),
            "gear": np.full(len(t), 5.0),
        }
    }
    cars = {"BBB": pd.DataFrame(raw["BBB"])}
    ahead = np.array(["BBB"] * len(t), dtype=object)
    ahead[:20] = None  # no car known at the start of the lap
    table = attach_car_ahead(ego, cars, ahead_id=ahead, gap_m=np.full(len(t), 30.0))
    return table, raw


def test_car_ahead_check_passes_on_causally_attached_channels():
    from src.f1_forecasting.plot_windows import verify_car_ahead

    table, raw = _traffic_lap()
    out = verify_car_ahead(table, raw)
    assert out["windows_checked"] > 0
    assert 0 < out["valid_step_fraction"] < 1
    assert out["car_ahead_reading_age_s"]["max"] == 0.0


def test_car_ahead_check_catches_wrong_values():
    from src.f1_forecasting.plot_windows import verify_car_ahead

    table, raw = _traffic_lap()
    table["ahead_speed"] = table["ahead_speed"] + 1.0
    with pytest.raises(AssertionError, match="differ from its raw readings"):
        verify_car_ahead(table, raw)


def test_car_ahead_check_needs_a_traffic_table():
    from src.f1_forecasting.plot_windows import verify_car_ahead

    with pytest.raises(ValueError):
        verify_car_ahead(_irregular_lap(), {})
