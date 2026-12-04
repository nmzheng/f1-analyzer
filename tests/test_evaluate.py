"""Hand-checked scores for baselines, both variants, and the three matrices."""

import csv
from pathlib import Path

import numpy as np
import pytest

from src.f1_forecasting.baselines import (
    linear_extrapolation_forecast,
    persistence_forecast,
    state_persistence_forecast,
)
from src.f1_forecasting.evaluate import (
    CANONICAL_CIRCUITS,
    WEEKEND_COLUMNS,
    collect_predictions,
    evaluate_run,
    export_metrics,
    improvement_rows,
    load_predictions,
    main,
    matrix_rows,
    save_predictions,
    synthetic_silverstone_demo,
)

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-8


def _run(y_true, y_pred, speed_history, weekend, session, **kwargs):
    defaults = {
        "run_id": "pilot",
        "training_circuit": "Silverstone",
        "test_circuit": "Silverstone",
        "seed": 0,
    }
    defaults.update(kwargs)
    return evaluate_run(
        y_true=y_true,
        y_pred=y_pred,
        speed_history=speed_history,
        weekend=weekend,
        session=session,
        **defaults,
    )


def _full(tables, **matches):
    rows = [row for row in tables.by_weekend if row["horizon"] == "full"]
    for key, value in matches.items():
        rows = [row for row in rows if row[key] == value]
    assert len(rows) == 1
    return rows[0]


def _matrix(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    header = rows[0]
    return header, {row[0]: row for row in rows[1:]}


def _csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_persistence_repeats_each_examples_latest_speed():
    forecast = persistence_forecast(np.array([100.0, 80.0]), 8)
    assert forecast.shape == (2, 8)
    assert np.array_equal(forecast[0], np.full(8, 100.0))
    assert np.array_equal(forecast[1], np.full(8, 80.0))


def test_linear_extrapolation_on_a_ten_kmh_ramp_uses_only_the_last_second():
    # Nine samples at 4 Hz. The last second ends at 100 and climbs at
    # 10 km/h per second. Older samples are flat at 90, not on that line.
    times = (np.arange(9) - 8) / 4.0
    ramp = np.where(times < -1.0, 90.0, 100.0 + 10.0 * times)
    history = np.vstack([ramp, ramp + 20.0])
    assert times[0] == pytest.approx(-2.0, abs=TOL)
    assert times[-1] == pytest.approx(0.0, abs=TOL)
    assert history[0, 0] == pytest.approx(90.0, abs=TOL)
    assert history[0, -1] == pytest.approx(100.0, abs=TOL)
    assert 100.0 + 10.0 * times[0] == pytest.approx(80.0, abs=TOL)
    assert history[1, -1] == pytest.approx(120.0, abs=TOL)

    forecast = linear_extrapolation_forecast(history, n_steps=8)
    first = np.array([102.5, 105.0, 107.5, 110.0, 112.5, 115.0, 117.5, 120.0])
    second = first + 20.0
    assert forecast.shape == (2, 8)
    assert forecast[0] == pytest.approx(first, abs=TOL)
    assert forecast[1] == pytest.approx(second, abs=TOL)


def test_constant_history_linear_forecast_equals_persistence():
    history = np.full((2, 40), 120.0)
    linear = linear_extrapolation_forecast(history, n_steps=8)
    held = persistence_forecast(history[:, -1], 8)
    assert np.array_equal(linear, held)
    assert np.array_equal(held, np.full((2, 8), 120.0))


def test_state_persistence_repeats_the_cutoff_state():
    latest = np.array([1, 0, 4])
    forecast = state_persistence_forecast(latest, 5)
    expected = np.array(
        [
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [4, 4, 4, 4, 4],
        ]
    )
    assert np.array_equal(forecast, expected)

    history = np.array(
        [
            [9, 9, 1],
            [8, 8, 0],
            [7, 7, 4],
        ]
    )
    assert np.array_equal(state_persistence_forecast(history, 5), expected)


def test_full_forecast_mae_rmse_and_point_horizons():
    errors = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    predicted = np.full((1, 8), 90.0)
    actual = predicted + errors
    history = np.full((1, 40), 100.0)
    expected_mae = float(np.mean(np.abs(errors)))
    expected_rmse = float(np.sqrt(np.mean(np.square(errors))))
    assert expected_mae == 9.0
    assert expected_rmse == pytest.approx(np.sqrt(102.0), abs=TOL)

    tables = _run(actual, predicted, history, ["2025-british-gp"], ["R"])
    by_horizon = {row["horizon"]: row for row in tables.by_weekend}
    assert list(by_horizon) == ["full", "0.5s", "1s", "2s"]
    assert by_horizon["full"]["mae"] == pytest.approx(expected_mae, abs=TOL)
    assert by_horizon["full"]["rmse"] == pytest.approx(expected_rmse, abs=TOL)
    assert by_horizon["0.5s"]["mae"] == pytest.approx(float(errors[1]), abs=TOL)
    assert by_horizon["1s"]["mae"] == pytest.approx(float(errors[3]), abs=TOL)
    assert by_horizon["2s"]["mae"] == pytest.approx(float(errors[7]), abs=TOL)
    assert float(errors[1]) == 4.0
    assert float(errors[3]) == 8.0
    assert float(errors[7]) == 16.0
    mean_of_reported_points = (4.0 + 8.0 + 16.0) / 3.0
    assert by_horizon["full"]["mae"] == pytest.approx(9.0, abs=TOL)
    assert abs(by_horizon["full"]["mae"] - mean_of_reported_points) > 0.1


def test_long_session_weekend_mae_is_unweighted():
    history = np.full((101, 40), 50.0)
    actual = np.full((101, 8), 50.0)
    predicted = np.full((101, 8), 50.0)
    predicted[1:] = 60.0
    tables = _run(
        actual,
        predicted,
        history,
        ["2025-bahrain"] * 101,
        ["A"] + ["B"] * 100,
        run_id="balance",
        test_circuit="Bahrain",
        seed=1,
    )
    sessions = {row["session"]: row for row in tables.by_session if row["horizon"] == "full"}
    assert sessions["A"]["mae"] == pytest.approx(0.0, abs=TOL)
    assert sessions["A"]["n_examples"] == 1
    assert sessions["B"]["mae"] == pytest.approx(10.0, abs=TOL)
    assert sessions["B"]["n_examples"] == 100

    expected = (sessions["A"]["mae"] + sessions["B"]["mae"]) / 2.0
    weighted = (1 * 0.0 + 100 * 10.0) / 101.0
    assert expected == pytest.approx(5.0, abs=TOL)
    assert weighted == pytest.approx(1000.0 / 101.0, abs=TOL)
    assert abs(expected - weighted) > 1.0

    full = _full(tables)
    assert full["mae"] == pytest.approx(expected, abs=TOL)
    assert full["n_examples"] == 101
    assert full["n_sessions"] == 2


def test_relative_improvement_uses_ratio_of_aggregated_maes():
    # Session A: model MAE 0, persistence MAE 10, ratio 1.
    # Session B: model MAE 30, persistence MAE 30, ratio 0.
    history = np.zeros((2, 40))
    actual = np.zeros((2, 8))
    predicted = np.zeros((2, 8))
    actual[0] = 10.0
    predicted[0] = 10.0
    actual[1] = 30.0
    predicted[1] = 0.0
    tables = _run(
        actual,
        predicted,
        history,
        ["w", "w"],
        ["A", "B"],
        run_id="relative",
        test_circuit="Monza",
    )
    sessions = {row["session"]: row for row in tables.by_session if row["horizon"] == "full"}
    ratio_a = (10.0 - 0.0) / 10.0
    ratio_b = (30.0 - 30.0) / 30.0
    mean_of_ratios = (ratio_a + ratio_b) / 2.0
    aggregated_mae = (0.0 + 30.0) / 2.0
    aggregated_persistence = (10.0 + 30.0) / 2.0
    ratio_of_means = (aggregated_persistence - aggregated_mae) / aggregated_persistence
    assert ratio_a == 1.0
    assert ratio_b == 0.0
    assert mean_of_ratios == 0.5
    assert aggregated_mae == 15.0
    assert aggregated_persistence == 20.0
    assert ratio_of_means == 0.25
    assert sessions["A"]["mae_relative_improvement_vs_persistence"] == pytest.approx(ratio_a, abs=TOL)
    assert sessions["B"]["mae_relative_improvement_vs_persistence"] == pytest.approx(ratio_b, abs=TOL)

    full = _full(tables)
    assert full["mae"] == pytest.approx(aggregated_mae, abs=TOL)
    assert full["persistence_mae"] == pytest.approx(aggregated_persistence, abs=TOL)
    assert full["mae_improvement_vs_persistence"] == pytest.approx(5.0, abs=TOL)
    assert full["mae_relative_improvement_vs_persistence"] == pytest.approx(ratio_of_means, abs=TOL)
    assert abs(full["mae_relative_improvement_vs_persistence"] - mean_of_ratios) > 0.1


def test_cell_relative_improvement_uses_weekend_means():
    # w1 has the two sessions above. w2 has model MAE 0 and persistence MAE 10.
    history = np.zeros((3, 40))
    history[2] = 10.0
    actual = np.zeros((3, 8))
    predicted = np.zeros((3, 8))
    actual[0] = 10.0
    predicted[0] = 10.0
    actual[1] = 30.0
    predicted[1] = 0.0
    tables = _run(actual, predicted, history, ["w1", "w1", "w2"], ["A", "B", "C"])
    weekends = {row["weekend"]: row for row in tables.by_weekend if row["horizon"] == "full"}
    assert weekends["w1"]["mae_relative_improvement_vs_persistence"] == pytest.approx(0.25, abs=TOL)
    assert weekends["w2"]["mae"] == pytest.approx(0.0, abs=TOL)
    assert weekends["w2"]["persistence_mae"] == pytest.approx(10.0, abs=TOL)
    assert weekends["w2"]["mae_relative_improvement_vs_persistence"] == pytest.approx(1.0, abs=TOL)

    mean_of_weekend_ratios = (0.25 + 1.0) / 2.0
    cell_mae = (15.0 + 0.0) / 2.0
    cell_persistence = (20.0 + 10.0) / 2.0
    ratio_of_weekend_means = (cell_persistence - cell_mae) / cell_persistence
    flat_session_mae = (0.0 + 30.0 + 0.0) / 3.0
    flat_session_persistence = (10.0 + 30.0 + 10.0) / 3.0
    ratio_of_flat_sessions = (flat_session_persistence - flat_session_mae) / flat_session_persistence
    assert mean_of_weekend_ratios == 0.625
    assert cell_mae == 7.5
    assert cell_persistence == 15.0
    assert ratio_of_weekend_means == 0.5
    assert ratio_of_flat_sessions == pytest.approx(0.4, abs=TOL)

    cell = next(row for row in matrix_rows([tables]) if row["horizon"] == "full")
    assert cell["mae"] == pytest.approx(cell_mae, abs=TOL)
    assert cell["persistence_mae"] == pytest.approx(cell_persistence, abs=TOL)
    assert cell["mae_relative_improvement_vs_persistence"] == pytest.approx(ratio_of_weekend_means, abs=TOL)
    assert abs(cell["mae_relative_improvement_vs_persistence"] - mean_of_weekend_ratios) > 0.1
    assert abs(cell["mae_relative_improvement_vs_persistence"] - ratio_of_flat_sessions) > 0.05
    assert cell["n_weekends"] == 2
    assert cell["n_sessions"] == 3
    assert cell["n_examples"] == 3


def test_brake_and_gear_metrics_match_hand_computed_counts():
    n_steps = 8
    brake_true_step = np.array([1, 1, 0, 0, 1, 0])
    brake_pred_step = np.array([1, 1, 1, 1, 0, 0])
    brake_last = np.array([1, 0, 0, 0, 1, 1])
    gear_true_step = np.array([3, 4, 4, 2, 3, 5])
    gear_pred_step = np.array([3, 4, 3, 2, 3, 4])
    gear_last = np.array([3, 4, 4, 1, 3, 5])
    n_examples = brake_true_step.size

    speed = np.full((n_examples, n_steps), 100.0)
    tables = evaluate_run(
        run_id="stage-b",
        training_circuit="Silverstone",
        test_circuit="Silverstone",
        seed=0,
        y_true=speed,
        y_pred=speed.copy(),
        y_pred_traffic_aware=speed.copy(),
        speed_history=np.full((n_examples, 40), 100.0),
        weekend=["synthetic-weekend"] * n_examples,
        session=["synthetic-session"] * n_examples,
        brake_true=np.repeat(brake_true_step[:, None], n_steps, axis=1),
        brake_pred=np.repeat(brake_pred_step[:, None], n_steps, axis=1),
        brake_pred_traffic_aware=np.repeat(brake_true_step[:, None], n_steps, axis=1),
        brake_state=np.column_stack([1 - brake_last, 1 - brake_last, brake_last]),
        gear_true=np.repeat(gear_true_step[:, None], n_steps, axis=1),
        gear_pred=np.repeat(gear_pred_step[:, None], n_steps, axis=1),
        gear_pred_traffic_aware=np.repeat(gear_true_step[:, None], n_steps, axis=1),
        gear_state=np.column_stack([np.zeros(n_examples), np.zeros(n_examples), gear_last]),
    )
    full = _full(tables, variant="driver-only")
    point = next(
        row for row in tables.by_weekend if row["horizon"] == "2s" and row["variant"] == "driver-only"
    )
    traffic = _full(tables, variant="traffic-aware")

    tp, fp, fn, tn = 16, 16, 8, 8
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    assert precision == 0.5
    assert recall == pytest.approx(2.0 / 3.0, abs=TOL)
    assert f1 == pytest.approx(4.0 / 7.0, abs=TOL)
    assert full["brake_tp"] == tp
    assert full["brake_fp"] == fp
    assert full["brake_fn"] == fn
    assert full["brake_tn"] == tn
    assert full["brake_n_true_on"] == tp + fn
    assert full["brake_n_true_off"] == tn + fp
    assert full["brake_n_pred_on"] == tp + fp
    assert full["brake_n_pred_off"] == tn + fn
    assert full["brake_n_true_on"] == 24
    assert full["brake_n_pred_on"] == 32
    assert full["brake_precision"] == pytest.approx(precision, abs=TOL)
    assert full["brake_recall"] == pytest.approx(recall, abs=TOL)
    assert full["brake_f1"] == pytest.approx(f1, abs=TOL)

    base_tp, base_fp, base_fn, base_tn = 16, 8, 8, 16
    base_precision = base_tp / (base_tp + base_fp)
    base_recall = base_tp / (base_tp + base_fn)
    base_f1 = 2 * base_precision * base_recall / (base_precision + base_recall)
    assert base_precision == pytest.approx(2.0 / 3.0, abs=TOL)
    assert base_recall == pytest.approx(2.0 / 3.0, abs=TOL)
    assert base_f1 == pytest.approx(2.0 / 3.0, abs=TOL)
    assert full["brake_persistence_tp"] == base_tp
    assert full["brake_persistence_fp"] == base_fp
    assert full["brake_persistence_fn"] == base_fn
    assert full["brake_persistence_tn"] == base_tn
    assert full["brake_persistence_precision"] == pytest.approx(base_precision, abs=TOL)
    assert full["brake_persistence_recall"] == pytest.approx(base_recall, abs=TOL)
    assert full["brake_persistence_f1"] == pytest.approx(base_f1, abs=TOL)

    assert full["gear_n_correct"] == 32
    assert full["gear_n_total"] == 48
    assert full["gear_accuracy"] == pytest.approx(32 / 48, abs=TOL)
    assert full["gear_persistence_n_correct"] == 40
    assert full["gear_persistence_n_total"] == 48
    assert full["gear_persistence_accuracy"] == pytest.approx(40 / 48, abs=TOL)
    assert full["gear_confusion"] == (
        (2, 2, 8),
        (3, 3, 16),
        (4, 3, 8),
        (4, 4, 8),
        (5, 4, 8),
    )
    assert full["gear_persistence_confusion"] == (
        (2, 1, 8),
        (3, 3, 16),
        (4, 4, 16),
        (5, 5, 8),
    )

    assert point["brake_tp"] == 2
    assert point["brake_fp"] == 2
    assert point["brake_fn"] == 1
    assert point["brake_tn"] == 1
    point_precision = 2 / (2 + 2)
    point_recall = 2 / (2 + 1)
    point_f1 = 2 * point_precision * point_recall / (point_precision + point_recall)
    assert point["brake_precision"] == pytest.approx(point_precision, abs=TOL)
    assert point["brake_recall"] == pytest.approx(point_recall, abs=TOL)
    assert point["brake_f1"] == pytest.approx(point_f1, abs=TOL)
    assert point["gear_n_correct"] == 4
    assert point["gear_n_total"] == 6
    assert point["gear_accuracy"] == pytest.approx(4 / 6, abs=TOL)
    assert point["gear_persistence_n_correct"] == 5
    assert point["gear_persistence_n_total"] == 6
    assert point["gear_persistence_accuracy"] == pytest.approx(5 / 6, abs=TOL)

    assert full["mae"] == pytest.approx(0.0, abs=TOL)
    assert full["mae_relative_improvement_vs_persistence"] == 0.0
    assert traffic["brake_tp"] == 24
    assert traffic["brake_fp"] == 0
    assert traffic["brake_fn"] == 0
    assert traffic["brake_tn"] == 24
    assert traffic["brake_precision"] == pytest.approx(1.0, abs=TOL)
    assert traffic["brake_recall"] == pytest.approx(1.0, abs=TOL)
    assert traffic["brake_f1"] == pytest.approx(1.0, abs=TOL)
    assert traffic["gear_n_correct"] == 48
    assert traffic["gear_accuracy"] == pytest.approx(1.0, abs=TOL)
    assert traffic["brake_persistence_tp"] == full["brake_persistence_tp"]
    assert traffic["gear_persistence_n_correct"] == full["gear_persistence_n_correct"]
    assert {row["weekend"] for row in tables.by_weekend} == {"synthetic-weekend"}
    assert {row["n_examples"] for row in tables.by_weekend} == {n_examples}


def test_three_matrices_are_unweighted_weekend_means(tmp_path):
    def one_weekend(weekend_id: str, n_examples: int, driver_error: float, traffic_error: float):
        history = np.full((n_examples, 40), 100.0)
        actual = np.full((n_examples, 8), 100.0)
        return evaluate_run(
            run_id="silverstone-seed0",
            training_circuit="Silverstone",
            test_circuit="Monaco",
            seed=0,
            y_true=actual,
            y_pred=np.full((n_examples, 8), 100.0 + driver_error),
            y_pred_traffic_aware=np.full((n_examples, 8), 100.0 + traffic_error),
            speed_history=history,
            weekend=[weekend_id] * n_examples,
            session=["R"] * n_examples,
        )

    short = one_weekend("short-weekend", 1, 10.0, 6.0)
    long = one_weekend("long-weekend", 50, 20.0, 8.0)
    driver_cell = (10.0 + 20.0) / 2.0
    traffic_cell = (6.0 + 8.0) / 2.0
    improvement = driver_cell - traffic_cell
    weighted_driver = (1 * 10.0 + 50 * 20.0) / 51.0
    weighted_traffic = (1 * 6.0 + 50 * 8.0) / 51.0
    assert driver_cell == 15.0
    assert traffic_cell == 7.0
    assert improvement == 8.0
    assert weighted_driver == pytest.approx(1010.0 / 51.0, abs=TOL)
    assert weighted_traffic == pytest.approx(406.0 / 51.0, abs=TOL)
    assert abs(driver_cell - weighted_driver) > 1.0

    export_metrics([short, long], tmp_path)
    driver = _matrix(tmp_path / "error_matrix_driver_only.csv")
    traffic = _matrix(tmp_path / "error_matrix_traffic_aware.csv")
    gained = _matrix(tmp_path / "error_matrix_improvement.csv")
    for header, _body in (driver, traffic, gained):
        assert header == ["training_circuit", *CANONICAL_CIRCUITS]
    monaco = header_index(driver[0], "Monaco")
    assert float(driver[1]["Silverstone"][monaco]) == pytest.approx(driver_cell, abs=TOL)
    assert float(traffic[1]["Silverstone"][monaco]) == pytest.approx(traffic_cell, abs=TOL)
    assert float(gained[1]["Silverstone"][monaco]) == pytest.approx(improvement, abs=TOL)
    assert abs(float(gained[1]["Silverstone"][monaco]) - (weighted_driver - weighted_traffic)) > 1.0
    for body in (driver[1], traffic[1], gained[1]):
        assert body["Silverstone"][header_index(driver[0], "Monza")] == ""
        assert body["Silverstone"][header_index(driver[0], "Silverstone")] == ""
        assert body["Silverstone"][header_index(driver[0], "Bahrain")] == ""
        assert body["Monza"][1:] == ["", "", "", ""]
        assert body["Monaco"][1:] == ["", "", "", ""]
        assert body["Bahrain"][1:] == ["", "", "", ""]

    long_rows = _csv_rows(tmp_path / "error_matrix_long.csv")
    driver_full = next(
        row for row in long_rows if row["variant"] == "driver-only" and row["horizon"] == "full"
    )
    assert float(driver_full["mae"]) == pytest.approx(driver_cell, abs=TOL)
    assert int(driver_full["n_weekends"]) == 2
    assert int(driver_full["n_sessions"]) == 2
    assert int(driver_full["n_examples"]) == 51
    half = next(row for row in long_rows if row["variant"] == "driver-only" and row["horizon"] == "0.5s")
    assert float(half["mae"]) == pytest.approx(driver_cell, abs=TOL)
    improvement_long = _csv_rows(tmp_path / "error_matrix_improvement_long.csv")
    improvement_full = next(row for row in improvement_long if row["horizon"] == "full")
    assert float(improvement_full["driver_only_mae"]) == pytest.approx(driver_cell, abs=TOL)
    assert float(improvement_full["traffic_aware_mae"]) == pytest.approx(traffic_cell, abs=TOL)
    assert float(improvement_full["improvement_mae"]) == pytest.approx(
        float(improvement_full["driver_only_mae"]) - float(improvement_full["traffic_aware_mae"]),
        abs=TOL,
    )


def test_zero_persistence_mae_blanks_relative_improvement(tmp_path):
    nonzero = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 110.0),
        np.full((1, 40), 100.0),
        ["nonzero-persistence"],
        ["R"],
        run_id="zero-baseline",
    )
    both_zero = _run(
        np.full((1, 8), 80.0),
        np.full((1, 8), 80.0),
        np.full((1, 40), 80.0),
        ["both-zero"],
        ["R"],
        run_id="zero-baseline",
    )
    nonzero_row = _full(nonzero)
    zero_row = _full(both_zero)
    assert nonzero_row["mae"] == pytest.approx(10.0, abs=TOL)
    assert nonzero_row["persistence_mae"] == 0.0
    assert nonzero_row["mae_improvement_vs_persistence"] == pytest.approx(-10.0, abs=TOL)
    assert nonzero_row["mae_relative_improvement_vs_persistence"] is None
    assert zero_row["mae"] == 0.0
    assert zero_row["persistence_mae"] == 0.0
    assert zero_row["mae_improvement_vs_persistence"] == 0.0
    assert zero_row["mae_relative_improvement_vs_persistence"] == 0.0

    export_metrics([nonzero, both_zero], tmp_path)
    rows = _csv_rows(tmp_path / "metrics_by_weekend.csv")
    nonzero_csv = next(row for row in rows if row["weekend"] == "nonzero-persistence" and row["horizon"] == "full")
    zero_csv = next(row for row in rows if row["weekend"] == "both-zero" and row["horizon"] == "full")
    assert nonzero_csv["mae_improvement_vs_persistence"] == "-10"
    assert nonzero_csv["mae_relative_improvement_vs_persistence"] == ""
    assert zero_csv["mae_relative_improvement_vs_persistence"] == "0"

    cell = next(row for row in matrix_rows([nonzero, both_zero]) if row["horizon"] == "full")
    assert cell["mae"] == pytest.approx(5.0, abs=TOL)
    assert cell["persistence_mae"] == 0.0
    assert cell["mae_relative_improvement_vs_persistence"] is None


def test_sample_rate_that_misses_half_second_raises():
    with pytest.raises(ValueError, match="0.5"):
        _run(
            np.full((1, 8), 100.0),
            np.full((1, 8), 100.0),
            np.full((1, 40), 100.0),
            ["2025-british-gp"],
            ["R"],
            sample_rate_hz=5.0,
        )


def test_non_finite_values_raise():
    base_true = np.full((1, 8), 100.0)
    base_pred = np.full((1, 8), 100.0)
    base_history = np.full((1, 40), 100.0)
    for field in ("y_true", "y_pred", "speed_history"):
        for bad in (np.nan, np.inf):
            arrays = {
                "y_true": base_true.copy(),
                "y_pred": base_pred.copy(),
                "speed_history": base_history.copy(),
            }
            arrays[field] = arrays[field].copy()
            arrays[field][0, 0] = bad
            with pytest.raises(ValueError, match="NaN or infinite"):
                _run(arrays["y_true"], arrays["y_pred"], arrays["speed_history"], ["w"], ["R"])


def test_two_run_ids_for_one_variant_raise():
    def one(run_id: str, error: float, variant: str = "driver-only"):
        return _run(
            np.full((1, 8), 100.0),
            np.full((1, 8), 100.0 + error),
            np.full((1, 40), 100.0),
            ["weekend-1"],
            ["R"],
            run_id=run_id,
            test_circuit="Bahrain",
            variant=variant,
        )

    with pytest.raises(ValueError, match="Multiple runs") as caught:
        matrix_rows([one("first", 4.0), one("rerun", 4.0)])
    message = str(caught.value)
    assert "first" in message
    assert "rerun" in message
    assert "driver-only" in message

    cells = matrix_rows([one("first", 4.0), one("traffic-run", 1.0, variant="traffic-aware")])
    improvements = [row for row in improvement_rows(cells) if row["horizon"] == "full"]
    assert len(improvements) == 1
    assert improvements[0]["driver_only_mae"] == pytest.approx(4.0, abs=TOL)
    assert improvements[0]["traffic_aware_mae"] == pytest.approx(1.0, abs=TOL)
    assert improvements[0]["improvement_mae"] == pytest.approx(3.0, abs=TOL)
    assert improvements[0]["driver_only_run_id"] == "first"
    assert improvements[0]["traffic_aware_run_id"] == "traffic-run"


def test_repeated_weekend_id_in_one_cell_raises():
    table = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 100.0),
        np.full((1, 40), 100.0),
        ["weekend-1"],
        ["R"],
        run_id="same-run",
    )
    with pytest.raises(ValueError, match="Weekend appears more than once") as caught:
        matrix_rows([table, table])
    assert "weekend-1" in str(caught.value)


def test_secondary_five_second_horizon_needs_a_real_step():
    short = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 100.0),
        np.full((1, 40), 100.0),
        ["w"],
        ["R"],
    )
    assert [row["horizon"] for row in short.by_weekend] == ["full", "0.5s", "1s", "2s"]
    with pytest.raises(ValueError, match="5"):
        _run(
            np.full((1, 8), 100.0),
            np.full((1, 8), 100.0),
            np.full((1, 40), 100.0),
            ["w"],
            ["R"],
            secondary_horizon_s=5.0,
        )

    errors = np.arange(1, 21, dtype=float)
    tables = _run(
        errors[None, :],
        np.zeros((1, 20)),
        np.zeros((1, 40)),
        ["w"],
        ["R"],
        secondary_horizon_s=5.0,
    )
    by_horizon = {row["horizon"]: row for row in tables.by_weekend}
    assert errors[19] == 20.0
    assert float(np.mean(errors)) == pytest.approx(10.5, abs=TOL)
    assert by_horizon["5s"]["mae"] == pytest.approx(float(errors[19]), abs=TOL)
    assert by_horizon["2s"]["mae"] == pytest.approx(float(errors[7]), abs=TOL)
    assert by_horizon["0.5s"]["mae"] == pytest.approx(float(errors[1]), abs=TOL)
    assert by_horizon["full"]["mae"] == pytest.approx(float(np.mean(errors)), abs=TOL)


def test_stage_b_throttle_and_rpm_scores_use_original_units():
    tables = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 100.0),
        np.full((1, 40), 100.0),
        ["w"],
        ["R"],
        throttle_true=np.full((1, 8), 55.0),
        throttle_pred=np.full((1, 8), 50.0),
        throttle_history=np.full((1, 40), 40.0),
        rpm_true=np.full((1, 8), 11000.0),
        rpm_pred=np.full((1, 8), 10900.0),
        rpm_history=np.full((1, 40), 10000.0),
    )
    full = _full(tables)
    point = next(row for row in tables.by_weekend if row["horizon"] == "1s")
    assert full["throttle_mae"] == pytest.approx(5.0, abs=TOL)
    assert full["throttle_rmse"] == pytest.approx(5.0, abs=TOL)
    assert full["throttle_persistence_mae"] == pytest.approx(15.0, abs=TOL)
    assert full["throttle_persistence_rmse"] == pytest.approx(15.0, abs=TOL)
    assert full["throttle_linear_mae"] == pytest.approx(15.0, abs=TOL)
    assert full["throttle_linear_rmse"] == pytest.approx(15.0, abs=TOL)
    assert full["rpm_mae"] == pytest.approx(100.0, abs=TOL)
    assert full["rpm_rmse"] == pytest.approx(100.0, abs=TOL)
    assert full["rpm_persistence_mae"] == pytest.approx(1000.0, abs=TOL)
    assert full["rpm_persistence_rmse"] == pytest.approx(1000.0, abs=TOL)
    assert full["rpm_linear_mae"] == pytest.approx(1000.0, abs=TOL)
    assert point["throttle_mae"] == pytest.approx(5.0, abs=TOL)
    assert point["rpm_mae"] == pytest.approx(100.0, abs=TOL)
    assert "brake_precision" not in full


def test_speed_only_stage_a_does_not_invent_traffic_or_five_seconds(tmp_path):
    tables = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 104.0),
        np.full((1, 40), 100.0),
        ["w"],
        ["R"],
    )
    full = _full(tables)
    assert full["variant"] == "driver-only"
    assert full["mae"] == pytest.approx(4.0, abs=TOL)
    assert [row["horizon"] for row in tables.by_weekend] == ["full", "0.5s", "1s", "2s"]
    assert "brake_precision" not in full
    assert "throttle_mae" not in full
    export_metrics([tables], tmp_path)
    assert (tmp_path / "error_matrix_driver_only.csv").is_file()
    assert not (tmp_path / "error_matrix_traffic_aware.csv").exists()
    assert not (tmp_path / "error_matrix_improvement.csv").exists()
    assert not (tmp_path / "error_matrix_improvement_long.csv").exists()
    header = _csv_rows(tmp_path / "metrics_by_weekend.csv")
    assert list(header[0]) == list(WEEKEND_COLUMNS)
    assert {row["horizon"] for row in header} == {"full", "0.5s", "1s", "2s"}


def test_traffic_aware_only_does_not_invent_a_driver_only_matrix(tmp_path):
    tables = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 102.0),
        np.full((1, 40), 100.0),
        ["w"],
        ["R"],
        variant="traffic-aware",
    )
    full = _full(tables)
    assert full["variant"] == "traffic-aware"
    assert full["mae"] == pytest.approx(2.0, abs=TOL)
    export_metrics([tables], tmp_path)
    assert (tmp_path / "error_matrix_traffic_aware.csv").is_file()
    assert not (tmp_path / "error_matrix_driver_only.csv").exists()
    assert not (tmp_path / "error_matrix_improvement.csv").exists()
    _header, body = _matrix(tmp_path / "error_matrix_traffic_aware.csv")
    assert float(body["Silverstone"][_header.index("Silverstone")]) == pytest.approx(2.0, abs=TOL)


def test_distinct_seeds_write_separate_matrices(tmp_path):
    tables = []
    for seed, error in ((0, 1.0), (1, 2.0)):
        tables.append(
            _run(
                np.full((1, 8), 100.0),
                np.full((1, 8), 100.0 + error),
                np.full((1, 40), 100.0),
                ["2025-british-gp"],
                ["R"],
                run_id=f"seed-{seed}",
                seed=seed,
            )
        )
    export_metrics(tables, tmp_path)
    assert not (tmp_path / "error_matrix.csv").exists()
    assert not (tmp_path / "error_matrix_driver_only.csv").exists()
    seed_0 = _matrix(tmp_path / "error_matrix_driver_only_seed_0.csv")
    seed_1 = _matrix(tmp_path / "error_matrix_driver_only_seed_1.csv")
    assert float(seed_0[1]["Silverstone"][seed_0[0].index("Silverstone")]) == pytest.approx(1.0, abs=TOL)
    assert float(seed_1[1]["Silverstone"][seed_1[0].index("Silverstone")]) == pytest.approx(2.0, abs=TOL)
    assert not (tmp_path / "error_matrix_traffic_aware_seed_0.csv").exists()


def test_prediction_round_trip_keeps_variant_and_mae(tmp_path):
    path = save_predictions(
        tmp_path / "silverstone.npz",
        y_true=np.full((2, 8), 100.0),
        y_pred=np.full((2, 8), 110.0),
        y_pred_traffic_aware=np.full((2, 8), 104.0),
        speed_history=np.full((2, 40), 100.0),
        weekend=["2025-british-gp", "2025-british-gp"],
        session=["R", "R"],
        run_id="file-round-trip",
        training_circuit="Silverstone",
        test_circuit="Silverstone",
        seed=3,
    )
    tables = evaluate_run(**load_predictions(path))
    driver = _full(tables, variant="driver-only")
    traffic = _full(tables, variant="traffic-aware")
    assert driver["mae"] == pytest.approx(10.0, abs=TOL)
    assert traffic["mae"] == pytest.approx(4.0, abs=TOL)
    assert driver["persistence_mae"] == 0.0
    assert driver["mae_relative_improvement_vs_persistence"] is None
    assert traffic["mae_relative_improvement_vs_persistence"] is None
    assert driver["seed"] == 3
    assert traffic["seed"] == 3
    gains = [row for row in improvement_rows(matrix_rows([tables])) if row["horizon"] == "full"]
    assert gains[0]["improvement_mae"] == pytest.approx(6.0, abs=TOL)


def test_checkpoint_predict_stacks_speeds():
    windows = np.zeros((2, 40, 6))
    windows[:, :, 0] = 150.0

    def predict(window):
        return [float(window[-1, 0])] * 8

    forecasts = collect_predictions(predict, windows)
    assert forecasts.shape == (2, 8)
    assert np.array_equal(forecasts, np.full((2, 8), 150.0))


def test_improvement_rejects_mismatched_weekend_ids():
    driver = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 110.0),
        np.full((1, 40), 100.0),
        ["weekend-a"],
        ["R"],
        run_id="driver-run",
    )
    traffic = _run(
        np.full((1, 8), 100.0),
        np.full((1, 8), 104.0),
        np.full((1, 40), 100.0),
        ["weekend-b"],
        ["R"],
        run_id="traffic-run",
        variant="traffic-aware",
    )
    with pytest.raises(ValueError, match="weekend ids differ"):
        improvement_rows(matrix_rows([driver, traffic]))


def test_synthetic_demo_matrices_match_the_hand_computed_maes(tmp_path):
    future = 100.0 + 8.0 * (np.arange(1, 9) / 4.0)
    assert future == pytest.approx([102.0, 104.0, 106.0, 108.0, 110.0, 112.0, 114.0, 116.0], abs=TOL)
    driver_home = float(np.mean(np.abs(future - 100.0)))
    driver_transfer = float(np.mean(np.abs(future - 90.0)))
    traffic_home = float(np.mean(np.abs(future - future)))
    traffic_transfer = float(np.mean(np.abs(future - 100.0)))
    home_rmse = float(np.sqrt(np.mean(np.square(future - 100.0))))
    assert driver_home == pytest.approx(9.0, abs=TOL)
    assert driver_transfer == pytest.approx(19.0, abs=TOL)
    assert traffic_home == 0.0
    assert traffic_transfer == pytest.approx(9.0, abs=TOL)
    assert driver_home - traffic_home == pytest.approx(9.0, abs=TOL)
    assert driver_transfer - traffic_transfer == pytest.approx(10.0, abs=TOL)
    assert home_rmse == pytest.approx(np.sqrt(102.0), abs=TOL)

    tables = synthetic_silverstone_demo()
    assert main(["--demo", "--out", str(tmp_path)]) == 0
    weekend_text = (tmp_path / "metrics_by_weekend.csv").read_text()
    assert "demo-silverstone-synthetic" in weekend_text
    assert "synthetic-weekend-a" in weekend_text
    assert "FastF1" not in weekend_text
    assert {row["horizon"] for row in _csv_rows(tmp_path / "metrics_by_weekend.csv")} == {
        "full",
        "0.5s",
        "1s",
        "2s",
    }

    driver = _matrix(tmp_path / "error_matrix_driver_only.csv")
    traffic = _matrix(tmp_path / "error_matrix_traffic_aware.csv")
    gained = _matrix(tmp_path / "error_matrix_improvement.csv")
    assert driver[0] == ["training_circuit", *CANONICAL_CIRCUITS]
    silverstone = driver[0].index("Silverstone")
    monaco = driver[0].index("Monaco")
    assert float(driver[1]["Silverstone"][silverstone]) == pytest.approx(driver_home, abs=TOL)
    assert float(driver[1]["Silverstone"][monaco]) == pytest.approx(driver_transfer, abs=TOL)
    assert float(traffic[1]["Silverstone"][silverstone]) == pytest.approx(traffic_home, abs=TOL)
    assert float(traffic[1]["Silverstone"][monaco]) == pytest.approx(traffic_transfer, abs=TOL)
    assert float(gained[1]["Silverstone"][silverstone]) == pytest.approx(driver_home - traffic_home, abs=TOL)
    assert float(gained[1]["Silverstone"][monaco]) == pytest.approx(driver_transfer - traffic_transfer, abs=TOL)
    for body in (driver[1], traffic[1], gained[1]):
        assert body["Silverstone"][driver[0].index("Monza")] == ""
        assert body["Silverstone"][driver[0].index("Bahrain")] == ""
        assert body["Monza"][1:] == ["", "", "", ""]
        assert body["Bahrain"][1:] == ["", "", "", ""]

    weekend_rows = _csv_rows(tmp_path / "metrics_by_weekend.csv")
    home_rows = [
        row
        for row in weekend_rows
        if row["test_circuit"] == "Silverstone" and row["variant"] == "driver-only" and row["horizon"] == "full"
    ]
    assert len(home_rows) == 2
    assert {row["weekend"] for row in home_rows} == {"synthetic-weekend-a", "synthetic-weekend-b"}
    assert {row["run_id"] for row in home_rows} == {"demo-silverstone-synthetic"}
    assert all(float(row["mae"]) == pytest.approx(driver_home, abs=TOL) for row in home_rows)
    assert all(float(row["rmse"]) == pytest.approx(home_rmse, abs=TOL) for row in home_rows)
    assert all(float(row["persistence_mae"]) == pytest.approx(driver_home, abs=TOL) for row in home_rows)
    assert all(float(row["linear_mae"]) == pytest.approx(0.0, abs=TOL) for row in home_rows)
    assert tables[0].by_weekend[0]["run_id"] == "demo-silverstone-synthetic"


def test_cli_requires_an_input():
    with pytest.raises(SystemExit):
        main([])


def test_silverstone_config_lists_spec_channels_and_unvalidated_pilot_settings():
    text = (ROOT / "configs" / "silverstone.yaml").read_text()
    assert "circuit: Silverstone" in text
    assert "fastf1_event: British Grand Prix" in text
    assert "member: 3" in text
    assert "settings_status: unvalidated_pilot" in text
    assert "This file does not claim that any" in text
    assert "session was downloaded or that a model was trained." in text
    assert (
        "driver_only_channels:\n"
        "  - speed\n"
        "  - throttle\n"
        "  - brake\n"
        "  - rpm\n"
        "  - gear\n"
        "  - lap_progress\n"
    ) in text
    assert (
        "traffic_aware_channels:\n"
        "  - distance_to_car_ahead\n"
        "  - car_ahead_speed\n"
        "  - relative_speed\n"
        "  - car_ahead_throttle\n"
        "  - car_ahead_brake\n"
        "  - car_ahead_rpm\n"
        "  - car_ahead_gear\n"
        "  - car_ahead_valid\n"
    ) in text
    for snippet in (
        "stage_a_target: speed",
        "sample_rate_hz: 4",
        "input_seconds: 10",
        "input_steps: 40",
        "primary_forecast_seconds: 2",
        "forecast_steps: 8",
        "secondary_forecast_seconds: 5",
        "stride_seconds: 1",
        "baseline_lookback_seconds: 1",
        "type: lstm",
        "layers: 2",
        "hidden_size: 64",
        "dropout: 0.1",
        "initialization: from_scratch",
        "name: adam",
        "learning_rate: 0.001",
        "batch_size: 128",
        "max_epochs: 50",
        "early_stopping_patience: 5",
        "early_stopping_on: validation_only",
    ):
        assert snippet in text
    assert "train:" not in text
    assert "2022" not in text
    assert "2025" not in text


def test_shim_reexports_the_f1_forecasting_modules():
    import src.evaluate as shim
    import src.f1_forecasting.baselines as baselines
    import src.f1_forecasting.evaluate as evaluate

    assert shim.evaluate_run is evaluate.evaluate_run
    assert shim.linear_extrapolation_forecast is baselines.linear_extrapolation_forecast
    assert shim.state_persistence_forecast is baselines.state_persistence_forecast
    assert shim.main is evaluate.main
    assert (ROOT / "src" / "f1_forecasting" / "evaluate.py").is_file()
    assert (ROOT / "src" / "f1_forecasting" / "baselines.py").is_file()


def header_index(header, name):
    return header.index(name)
