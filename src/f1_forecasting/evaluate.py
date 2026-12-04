"""Score driver-only and traffic-aware telemetry forecasts.

Stage A scores the future speed sequence in km/h. When throttle, RPM,
brake, and gear arrays are supplied, stage B scores those channels too.
Speed, throttle, and RPM use MAE and RMSE in original units. Brake uses
precision, recall, F1, and class counts, with brake=1 as the positive
class. Gear uses accuracy and a confusion matrix.

Baselines use the same windows and horizons as the forecasts. Persistence
repeats the latest observed continuous value. Linear extrapolation is a
least-squares fit on the previous second. State persistence repeats the
latest brake state and gear. History is chronological and the last column
is the cutoff.

Aggregation, so a long session cannot dominate the reported number:

- A session metric is the micro average over windows in that session.
- A weekend metric is the unweighted mean of its session metrics.
- A matrix cell is the unweighted mean of its weekend metrics.
- Relative improvement and the traffic-context improvement are recomputed
  from those aggregated MAEs, not averaged as ratios.
- Seeds are not averaged together. Each seed gets its own matrices.

Class counts and confusion counts are sums. Rates are unweighted means of
the session rates.

The three full-forecast matrices are driver-only speed MAE, traffic-aware
speed MAE, and driver-only MAE minus traffic-aware MAE. Positive means the
traffic-aware forecast is closer. Missing circuit pairs stay blank.

Point horizons are the 4 Hz steps at 0.5s, 1s, and 2s, plus the full
primary forecast. A secondary horizon such as 5s is scored only when the
caller asks and that step exists.

``python -m src.evaluate <file.npz> --out results`` writes the CSVs.
``--demo`` writes a labeled synthetic Silverstone run. That demo is not
FastF1 data and not a trained model.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.f1_forecasting.baselines import (
    linear_extrapolation_forecast,
    persistence_forecast,
    state_persistence_forecast,
)

CANONICAL_CIRCUITS = ("Monza", "Monaco", "Silverstone", "Bahrain")
POINT_HORIZONS_S = (0.5, 1.0, 2.0)
DRIVER_ONLY = "driver-only"
TRAFFIC_AWARE = "traffic-aware"
VARIANTS = (DRIVER_ONLY, TRAFFIC_AWARE)

AVERAGED_KEYS = (
    "mae",
    "rmse",
    "persistence_mae",
    "persistence_rmse",
    "linear_mae",
    "linear_rmse",
    "throttle_mae",
    "throttle_rmse",
    "throttle_persistence_mae",
    "throttle_persistence_rmse",
    "throttle_linear_mae",
    "throttle_linear_rmse",
    "rpm_mae",
    "rpm_rmse",
    "rpm_persistence_mae",
    "rpm_persistence_rmse",
    "rpm_linear_mae",
    "rpm_linear_rmse",
    "brake_precision",
    "brake_recall",
    "brake_f1",
    "brake_persistence_precision",
    "brake_persistence_recall",
    "brake_persistence_f1",
    "gear_accuracy",
    "gear_persistence_accuracy",
)

SUMMED_KEYS = (
    "n_examples",
    "brake_tp",
    "brake_fp",
    "brake_fn",
    "brake_tn",
    "brake_n_true_on",
    "brake_n_true_off",
    "brake_n_pred_on",
    "brake_n_pred_off",
    "brake_persistence_tp",
    "brake_persistence_fp",
    "brake_persistence_fn",
    "brake_persistence_tn",
    "brake_persistence_n_true_on",
    "brake_persistence_n_true_off",
    "brake_persistence_n_pred_on",
    "brake_persistence_n_pred_off",
    "gear_n_correct",
    "gear_n_total",
    "gear_persistence_n_correct",
    "gear_persistence_n_total",
)

OPTIONAL_COLUMNS = (
    "throttle_mae",
    "throttle_rmse",
    "throttle_persistence_mae",
    "throttle_persistence_rmse",
    "throttle_linear_mae",
    "throttle_linear_rmse",
    "rpm_mae",
    "rpm_rmse",
    "rpm_persistence_mae",
    "rpm_persistence_rmse",
    "rpm_linear_mae",
    "rpm_linear_rmse",
    "brake_precision",
    "brake_recall",
    "brake_f1",
    "brake_tp",
    "brake_fp",
    "brake_fn",
    "brake_tn",
    "brake_n_true_on",
    "brake_n_true_off",
    "brake_n_pred_on",
    "brake_n_pred_off",
    "brake_persistence_precision",
    "brake_persistence_recall",
    "brake_persistence_f1",
    "brake_persistence_tp",
    "brake_persistence_fp",
    "brake_persistence_fn",
    "brake_persistence_tn",
    "brake_persistence_n_true_on",
    "brake_persistence_n_true_off",
    "brake_persistence_n_pred_on",
    "brake_persistence_n_pred_off",
    "gear_accuracy",
    "gear_n_correct",
    "gear_n_total",
    "gear_confusion",
    "gear_persistence_accuracy",
    "gear_persistence_n_correct",
    "gear_persistence_n_total",
    "gear_persistence_confusion",
)

_SPEED_COLUMNS = (
    "mae",
    "rmse",
    "persistence_mae",
    "persistence_rmse",
    "linear_mae",
    "linear_rmse",
    "mae_improvement_vs_persistence",
    "mae_relative_improvement_vs_persistence",
)

SESSION_COLUMNS = (
    "run_id",
    "training_circuit",
    "test_circuit",
    "variant",
    "weekend",
    "session",
    "seed",
    "horizon",
    *_SPEED_COLUMNS,
    "n_examples",
)

WEEKEND_COLUMNS = (
    "run_id",
    "training_circuit",
    "test_circuit",
    "variant",
    "weekend",
    "seed",
    "horizon",
    *_SPEED_COLUMNS,
    "n_sessions",
    "n_examples",
)

CELL_COLUMNS = (
    "run_id",
    "training_circuit",
    "test_circuit",
    "variant",
    "seed",
    "horizon",
    *_SPEED_COLUMNS,
    "n_weekends",
    "n_sessions",
    "n_examples",
)

IMPROVEMENT_COLUMNS = (
    "driver_only_run_id",
    "traffic_aware_run_id",
    "training_circuit",
    "test_circuit",
    "seed",
    "horizon",
    "driver_only_mae",
    "traffic_aware_mae",
    "improvement_mae",
    "n_weekends",
)

_MATRIX_KIND = {
    DRIVER_ONLY: "driver_only",
    TRAFFIC_AWARE: "traffic_aware",
}


@dataclass(frozen=True)
class MetricTables:
    """Session rows and the weekend rows aggregated from them."""

    by_session: tuple[dict, ...]
    by_weekend: tuple[dict, ...]


def collect_predictions(predict, input_windows: np.ndarray) -> np.ndarray:
    """Call ``predict`` once per window and stack the forecast steps.

    ``input_windows`` is ``(n_examples, timesteps, channels)`` or one window
    ``(timesteps, channels)``. Each call returns one finite value per future
    step. This helper does not score the forecast.
    """

    windows = np.asarray(input_windows)
    if windows.ndim == 2:
        windows = windows[None, ...]
    if windows.ndim != 3 or windows.shape[0] == 0:
        raise ValueError("input_windows must have shape (n_examples, timesteps, channels)")

    rows: list[np.ndarray] = []
    width: int | None = None
    for index in range(windows.shape[0]):
        forecast = np.asarray(predict(windows[index]), dtype=np.float64).reshape(-1)
        _require_finite(f"predict output for window {index}", forecast)
        if width is None:
            width = int(forecast.shape[0])
        elif forecast.shape[0] != width:
            raise ValueError("predict must return the same number of steps for every window")
        if width < 1:
            raise ValueError("predict must return at least one future step")
        rows.append(forecast)
    return np.stack(rows, axis=0)


def evaluate_run(
    *,
    run_id: str,
    training_circuit: str,
    test_circuit: str,
    seed: int,
    y_true: np.ndarray,
    y_pred: np.ndarray | None = None,
    y_pred_traffic_aware: np.ndarray | None = None,
    variant: str = DRIVER_ONLY,
    speed_history: np.ndarray,
    weekend: list[str] | tuple[str, ...] | np.ndarray,
    session: list[str] | tuple[str, ...] | np.ndarray,
    sample_rate_hz: float = 4.0,
    lookback_seconds: float = 1.0,
    secondary_horizon_s: float | None = None,
    throttle_true: np.ndarray | None = None,
    throttle_pred: np.ndarray | None = None,
    throttle_pred_traffic_aware: np.ndarray | None = None,
    throttle_history: np.ndarray | None = None,
    rpm_true: np.ndarray | None = None,
    rpm_pred: np.ndarray | None = None,
    rpm_pred_traffic_aware: np.ndarray | None = None,
    rpm_history: np.ndarray | None = None,
    brake_true: np.ndarray | None = None,
    brake_pred: np.ndarray | None = None,
    brake_pred_traffic_aware: np.ndarray | None = None,
    brake_state: np.ndarray | None = None,
    gear_true: np.ndarray | None = None,
    gear_pred: np.ndarray | None = None,
    gear_pred_traffic_aware: np.ndarray | None = None,
    gear_state: np.ndarray | None = None,
) -> MetricTables:
    """Score one specialist on one test circuit.

    ``y_true`` and each speed forecast have shape ``(n_examples, n_steps)``
    in km/h. ``y_pred`` belongs to ``variant``. Pass ``y_pred_traffic_aware``
    to score both variants on these same windows. Stage A needs only speed.
    Stage B channels are scored only when their targets, history, and a
    prediction for every supplied variant are all present.
    """

    actual = _as_float_2d("y_true", y_true)
    history = _as_float_2d("speed_history", speed_history)
    if actual.shape[0] == 0 or actual.shape[1] == 0:
        raise ValueError("y_true must have shape (n_examples, n_steps) with both dimensions non-zero")
    if history.shape[0] != actual.shape[0] or history.shape[1] < 1:
        raise ValueError("speed_history must have shape (n_examples, timesteps)")
    _require_finite("y_true", actual)
    _require_finite("speed_history", history)

    n_examples, n_steps = actual.shape
    forecasts = _speed_forecasts(variant, y_pred, y_pred_traffic_aware, actual.shape)
    horizons = _horizon_specs(n_steps, sample_rate_hz, secondary_horizon_s)
    weekends = _labels("weekend", weekend, n_examples)
    sessions = _labels("session", session, n_examples)
    held = persistence_forecast(history[:, -1], n_steps)
    linear = linear_extrapolation_forecast(
        history,
        n_steps,
        sample_rate_hz=sample_rate_hz,
        lookback_seconds=lookback_seconds,
    )
    continuous = {
        "throttle": _continuous_channel(
            "throttle",
            throttle_true,
            throttle_history,
            throttle_pred,
            throttle_pred_traffic_aware,
            variant,
            forecasts,
            n_steps,
            sample_rate_hz,
            lookback_seconds,
        ),
        "rpm": _continuous_channel(
            "rpm",
            rpm_true,
            rpm_history,
            rpm_pred,
            rpm_pred_traffic_aware,
            variant,
            forecasts,
            n_steps,
            sample_rate_hz,
            lookback_seconds,
        ),
    }
    brake = _discrete_channel(
        "brake",
        brake_true,
        brake_state,
        brake_pred,
        brake_pred_traffic_aware,
        variant,
        forecasts,
        n_steps,
        binary=True,
    )
    gear = _discrete_channel(
        "gear",
        gear_true,
        gear_state,
        gear_pred,
        gear_pred_traffic_aware,
        variant,
        forecasts,
        n_steps,
        binary=False,
    )

    identity = {
        "run_id": str(run_id),
        "training_circuit": str(training_circuit),
        "test_circuit": str(test_circuit),
        "seed": int(seed),
    }
    session_order = list(dict.fromkeys(zip(weekends, sessions)))
    session_rows: list[dict] = []
    for variant_name, predicted in forecasts.items():
        for horizon_name, step in horizons:
            for weekend_id, session_id in session_order:
                indices = [
                    index
                    for index, labels in enumerate(zip(weekends, sessions))
                    if labels == (weekend_id, session_id)
                ]
                metrics = _window_metrics(actual, predicted, held, linear, indices, step)
                metrics.update(_stage_b_metrics(continuous, brake, gear, variant_name, indices, step))
                session_rows.append(
                    {
                        **identity,
                        "variant": variant_name,
                        "weekend": weekend_id,
                        "session": session_id,
                        "horizon": horizon_name,
                        **metrics,
                        **_improvement(metrics["persistence_mae"], metrics["mae"]),
                    }
                )

    weekend_rows: list[dict] = []
    weekend_order = list(dict.fromkeys(weekends))
    for variant_name in forecasts:
        for horizon_name, _step in horizons:
            for weekend_id in weekend_order:
                members = [
                    row
                    for row in session_rows
                    if row["variant"] == variant_name
                    and row["weekend"] == weekend_id
                    and row["horizon"] == horizon_name
                ]
                weekend_rows.append(
                    {
                        **identity,
                        "variant": variant_name,
                        "weekend": weekend_id,
                        "horizon": horizon_name,
                        **_macro(members),
                    }
                )
    return MetricTables(tuple(session_rows), tuple(weekend_rows))


def matrix_rows(tables: list[MetricTables] | tuple[MetricTables, ...]) -> list[dict]:
    """Macro-average weekend rows into one row per circuit pair, variant, seed, and horizon.

    Two run ids for the same training circuit, test circuit, variant, and
    seed are rejected. A weekend id that appears twice in that cell is
    rejected too.
    """

    grouped: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for table in tables:
        for row in table.by_weekend:
            key = (
                row["training_circuit"],
                row["test_circuit"],
                row["variant"],
                row["seed"],
                row["horizon"],
            )
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(row)

    cells: list[dict] = []
    for key in order:
        members = grouped[key]
        run_ids = list(dict.fromkeys(row["run_id"] for row in members))
        weekend_ids = [row["weekend"] for row in members]
        training, test, variant_name, seed, horizon = key
        where = (
            f"training={training} test={test} variant={variant_name} "
            f"seed={seed} horizon={horizon}"
        )
        if len(run_ids) > 1:
            raise ValueError(f"Multiple runs for {where}: {', '.join(run_ids)}")
        if len(weekend_ids) != len(set(weekend_ids)):
            raise ValueError(f"Weekend appears more than once for {where}: {', '.join(weekend_ids)}")
        summary = _macro(members)
        cells.append(
            {
                "run_id": run_ids[0],
                "training_circuit": training,
                "test_circuit": test,
                "variant": variant_name,
                "seed": seed,
                "horizon": horizon,
                **summary,
                "n_weekends": len(members),
                "n_sessions": summary["n_sessions"],
                "n_examples": summary["n_examples"],
                "weekend_ids": tuple(weekend_ids),
            }
        )
    return cells


def improvement_rows(cells: list[dict]) -> list[dict]:
    """Subtract aggregated traffic-aware speed MAE from driver-only speed MAE.

    The subtraction uses the cell MAEs. It is not a mean of per-window ratios.
    Pairs whose weekend ids differ are rejected. A variant with no partner
    does not invent an improvement.
    """

    paired: dict[tuple, dict[str, dict]] = {}
    order: list[tuple] = []
    for row in cells:
        key = (row["training_circuit"], row["test_circuit"], row["seed"], row["horizon"])
        if key not in paired:
            paired[key] = {}
            order.append(key)
        paired[key][row["variant"]] = row

    improvements: list[dict] = []
    for key in order:
        variants = paired[key]
        driver = variants.get(DRIVER_ONLY)
        traffic = variants.get(TRAFFIC_AWARE)
        if driver is None or traffic is None:
            continue
        training, test, seed, horizon = key
        if set(driver["weekend_ids"]) != set(traffic["weekend_ids"]):
            raise ValueError(
                "Driver-only and traffic-aware weekend ids differ for "
                f"training={training} test={test} seed={seed} horizon={horizon}"
            )
        driver_mae = float(driver["mae"])
        traffic_mae = float(traffic["mae"])
        improvements.append(
            {
                "driver_only_run_id": driver["run_id"],
                "traffic_aware_run_id": traffic["run_id"],
                "training_circuit": training,
                "test_circuit": test,
                "seed": seed,
                "horizon": horizon,
                "driver_only_mae": driver_mae,
                "traffic_aware_mae": traffic_mae,
                "improvement_mae": driver_mae - traffic_mae,
                "n_weekends": driver["n_weekends"],
            }
        )
    return improvements


def export_metrics(tables: list[MetricTables] | tuple[MetricTables, ...], out_dir: Path | str) -> dict[str, Path]:
    """Write session, weekend, long-matrix, and three wide 4x4 CSV files.

    Wide matrices use the full primary forecast only. A variant that was not
    scored does not get a blank matrix, and the improvement matrix is written
    only for pairs that have both variants.
    """

    destination = Path(out_dir)
    destination.mkdir(parents=True, exist_ok=True)
    session_rows = [row for table in tables for row in table.by_session]
    weekend_rows = [row for table in tables for row in table.by_weekend]
    cells = matrix_rows(tables)
    improvements = improvement_rows(cells)

    written = {
        "metrics_by_session": destination / "metrics_by_session.csv",
        "metrics_by_weekend": destination / "metrics_by_weekend.csv",
        "error_matrix_long": destination / "error_matrix_long.csv",
    }
    _write_csv(written["metrics_by_session"], _columns_for(SESSION_COLUMNS, session_rows), session_rows)
    _write_csv(written["metrics_by_weekend"], _columns_for(WEEKEND_COLUMNS, weekend_rows), weekend_rows)
    _write_csv(written["error_matrix_long"], _columns_for(CELL_COLUMNS, cells), cells)
    if improvements:
        path = destination / "error_matrix_improvement_long.csv"
        _write_csv(path, IMPROVEMENT_COLUMNS, improvements)
        written["error_matrix_improvement_long"] = path

    full_cells = [row for row in cells if row["horizon"] == "full"]
    full_improvements = [row for row in improvements if row["horizon"] == "full"]
    seeds = list(dict.fromkeys(row["seed"] for row in full_cells))
    multiple = len(seeds) > 1
    for seed in seeds:
        seed_cells = [row for row in full_cells if row["seed"] == seed]
        for variant_name, kind in _MATRIX_KIND.items():
            variant_rows = [row for row in seed_cells if row["variant"] == variant_name]
            if not variant_rows:
                continue
            path = destination / _matrix_filename(kind, seed, multiple)
            _write_wide_matrix(path, variant_rows, "mae")
            written[f"{kind}_{seed}"] = path
        seed_improvements = [row for row in full_improvements if row["seed"] == seed]
        if seed_improvements:
            path = destination / _matrix_filename("improvement", seed, multiple)
            _write_wide_matrix(path, seed_improvements, "improvement_mae")
            written[f"improvement_{seed}"] = path
    return written


def save_predictions(
    path: Path | str,
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    speed_history: np.ndarray,
    weekend: list[str] | tuple[str, ...] | np.ndarray,
    session: list[str] | tuple[str, ...] | np.ndarray,
    run_id: str,
    training_circuit: str,
    test_circuit: str,
    seed: int,
    sample_rate_hz: float = 4.0,
    variant: str = DRIVER_ONLY,
    y_pred_traffic_aware: np.ndarray | None = None,
    secondary_horizon_s: float | None = None,
) -> Path:
    """Write the NPZ contract that :func:`load_predictions` reads back.

    Speeds are km/h. ``variant`` is the variant stored in ``y_pred``.
    ``y_pred_traffic_aware`` is optional and scores the second variant on
    the same windows.
    """

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    destination = Path(path)
    if destination.suffix != ".npz":
        destination = destination.with_suffix(".npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "y_true": np.asarray(y_true, dtype=np.float64),
        "y_pred": np.asarray(y_pred, dtype=np.float64),
        "speed_history": np.asarray(speed_history, dtype=np.float64),
        "weekend": np.asarray(list(weekend)),
        "session": np.asarray(list(session)),
        "run_id": np.asarray(str(run_id)),
        "training_circuit": np.asarray(str(training_circuit)),
        "test_circuit": np.asarray(str(test_circuit)),
        "seed": np.int64(seed),
        "sample_rate_hz": np.float64(sample_rate_hz),
        "variant": np.asarray(str(variant)),
    }
    if y_pred_traffic_aware is not None:
        payload["y_pred_traffic_aware"] = np.asarray(y_pred_traffic_aware, dtype=np.float64)
    if secondary_horizon_s is not None:
        payload["secondary_horizon_s"] = np.float64(secondary_horizon_s)
    np.savez(destination, **payload)
    return destination


def load_predictions(path: Path | str) -> dict:
    """Load an NPZ written by :func:`save_predictions` into ``evaluate_run`` kwargs."""

    with np.load(path, allow_pickle=False) as stored:
        loaded = {
            "y_true": stored["y_true"],
            "y_pred": stored["y_pred"],
            "speed_history": stored["speed_history"],
            "weekend": stored["weekend"].tolist(),
            "session": stored["session"].tolist(),
            "run_id": str(stored["run_id"].item()),
            "training_circuit": str(stored["training_circuit"].item()),
            "test_circuit": str(stored["test_circuit"].item()),
            "seed": int(stored["seed"].item()),
            "sample_rate_hz": float(stored["sample_rate_hz"].item()),
            "variant": str(stored["variant"].item()) if "variant" in stored.files else DRIVER_ONLY,
        }
        if "y_pred_traffic_aware" in stored.files:
            loaded["y_pred_traffic_aware"] = stored["y_pred_traffic_aware"]
        if "secondary_horizon_s" in stored.files:
            loaded["secondary_horizon_s"] = float(stored["secondary_horizon_s"].item())
        return loaded


def synthetic_silverstone_demo() -> list[MetricTables]:
    """Labeled synthetic demo. Not FastF1 measurements and not a trained model.

    The cutoff speed is 100 km/h. Truth then rises at 8 km/h per second.
    At 4 Hz the eight future speeds are 102, 104, 106, 108, 110, 112, 114, 116.

    Driver-only repeats 100 km/h on Silverstone. Absolute errors are
    2, 4, 6, 8, 10, 12, 14, 16, so the full-forecast MAE is 9 km/h.
    On the synthetic Monaco transfer, driver-only repeats 90 km/h.
    Those errors run from 12 through 26, and the MAE is 19 km/h.

    Traffic-aware matches the truth on Silverstone, so its MAE is 0.
    On Monaco it repeats 100 km/h, so its MAE is 9.
    Improvement, driver-only MAE minus traffic-aware MAE, is 9 on
    Silverstone and 10 on Monaco.

    The linear baseline matches the ramp, so its MAE is 0. The two synthetic
    weekends are identical, so the unweighted weekend mean equals the window
    MAE. The arrays have eight steps, so the 5-second horizon is not scored.
    Run id: ``demo-silverstone-synthetic``.
    """

    history = _ramp_history(last_speed=100.0, slope_per_second=8.0)
    future = _ramp_future(last_speed=100.0, slope_per_second=8.0, n_steps=8)
    persistence = np.full(8, 100.0)
    low = np.full(8, 90.0)
    weekends = ["synthetic-weekend-a", "synthetic-weekend-a", "synthetic-weekend-b", "synthetic-weekend-b"]
    sessions = ["synthetic-session", "synthetic-session", "synthetic-session", "synthetic-session"]
    shared = {
        "run_id": "demo-silverstone-synthetic",
        "training_circuit": "Silverstone",
        "seed": 0,
        "speed_history": np.tile(history, (4, 1)),
        "weekend": weekends,
        "session": sessions,
        "y_true": np.tile(future, (4, 1)),
    }
    familiar = evaluate_run(
        **shared,
        test_circuit="Silverstone",
        y_pred=np.tile(persistence, (4, 1)),
        y_pred_traffic_aware=np.tile(future, (4, 1)),
    )
    transfer = evaluate_run(
        **shared,
        test_circuit="Monaco",
        y_pred=np.tile(low, (4, 1)),
        y_pred_traffic_aware=np.tile(persistence, (4, 1)),
    )
    return [familiar, transfer]


def main(argv: list[str] | None = None) -> int:
    """Export metrics for prediction NPZ files, or for the synthetic demo."""

    parser = argparse.ArgumentParser(
        prog="python -m src.evaluate",
        description=(
            "Score telemetry forecasts and export driver-only, traffic-aware, "
            "and traffic-improvement matrices. Speeds are km/h."
        ),
    )
    parser.add_argument(
        "predictions",
        nargs="*",
        help="NPZ files written by save_predictions(). Speeds are km/h.",
    )
    parser.add_argument(
        "--out",
        default="results",
        help="Directory for the CSV files. Default: results",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Export the labeled synthetic Silverstone demo. "
            "It is not FastF1 data and not a trained model."
        ),
    )
    args = parser.parse_args(argv)
    if not args.predictions and not args.demo:
        parser.error("pass at least one NPZ file, or --demo")

    tables: list[MetricTables] = []
    if args.demo:
        print("synthetic demo: not FastF1 measurements and not a trained model")
        tables.extend(synthetic_silverstone_demo())
    for prediction_path in args.predictions:
        tables.append(evaluate_run(**load_predictions(prediction_path)))

    written = export_metrics(tables, args.out)
    for label, path in written.items():
        print(f"{label}: {path}")
    return 0


def _speed_forecasts(variant: str, y_pred, y_pred_traffic_aware, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    forecasts: dict[str, np.ndarray] = {}
    if y_pred is not None:
        forecasts[variant] = _as_float_2d("y_pred", y_pred, shape)
        _require_finite("y_pred", forecasts[variant])
    if y_pred_traffic_aware is not None:
        if variant == TRAFFIC_AWARE:
            raise ValueError("pass the traffic-aware forecast as y_pred when variant is traffic-aware")
        forecasts[TRAFFIC_AWARE] = _as_float_2d("y_pred_traffic_aware", y_pred_traffic_aware, shape)
        _require_finite("y_pred_traffic_aware", forecasts[TRAFFIC_AWARE])
    if not forecasts:
        raise ValueError("pass y_pred, or y_pred and y_pred_traffic_aware")
    return {name: forecasts[name] for name in VARIANTS if name in forecasts}


def _continuous_channel(
    name: str,
    truth,
    history,
    primary_pred,
    traffic_pred,
    primary_variant: str,
    speed_forecasts: dict[str, np.ndarray],
    n_steps: int,
    sample_rate_hz: float,
    lookback_seconds: float,
):
    supplied = [truth, history, primary_pred, traffic_pred]
    if all(value is None for value in supplied):
        return None
    if truth is None or history is None or (primary_pred is None and traffic_pred is None):
        raise ValueError(f"{name} needs targets, history, and a prediction for each variant")
    shape = (speed_forecasts[next(iter(speed_forecasts))].shape[0], n_steps)
    actual = _as_float_2d(f"{name}_true", truth, shape)
    series = _as_float_2d(f"{name}_history", history)
    if series.shape[0] != shape[0] or series.shape[1] < 1:
        raise ValueError(f"{name}_history must have shape (n_examples, timesteps)")
    _require_finite(f"{name}_true", actual)
    _require_finite(f"{name}_history", series)
    forecasts = _paired_forecasts(name, primary_variant, primary_pred, traffic_pred, speed_forecasts, shape, binary=False)
    return {
        "truth": actual,
        "persistence": persistence_forecast(series[:, -1], n_steps),
        "linear": linear_extrapolation_forecast(
            series,
            n_steps,
            sample_rate_hz=sample_rate_hz,
            lookback_seconds=lookback_seconds,
        ),
        "forecasts": forecasts,
    }


def _discrete_channel(
    name: str,
    truth,
    state,
    primary_pred,
    traffic_pred,
    primary_variant: str,
    speed_forecasts: dict[str, np.ndarray],
    n_steps: int,
    binary: bool,
):
    supplied = [truth, state, primary_pred, traffic_pred]
    if all(value is None for value in supplied):
        return None
    if truth is None or state is None or (primary_pred is None and traffic_pred is None):
        raise ValueError(f"{name} needs targets, the cutoff state, and a prediction for each variant")
    n_examples = next(iter(speed_forecasts.values())).shape[0]
    shape = (n_examples, n_steps)
    actual = _as_labels(f"{name}_true", truth, shape, binary=binary)
    observed = _as_state(f"{name}_state", state, n_examples, binary=binary)
    _require_finite(f"{name}_state", np.asarray(observed, dtype=np.float64))
    forecasts = _paired_forecasts(name, primary_variant, primary_pred, traffic_pred, speed_forecasts, shape, binary=binary)
    return {
        "truth": actual,
        "persistence": _as_labels(
            f"{name}_persistence",
            state_persistence_forecast(observed, n_steps),
            shape,
            binary=binary,
        ),
        "forecasts": forecasts,
    }


def _paired_forecasts(name, primary_variant, primary_pred, traffic_pred, speed_forecasts, shape, binary: bool):
    forecasts = {}
    if primary_pred is not None:
        forecasts[primary_variant] = _as_channel_forecast(f"{name}_pred", primary_pred, shape, binary)
    if traffic_pred is not None:
        if primary_variant == TRAFFIC_AWARE:
            raise ValueError(f"pass the traffic-aware {name} forecast as {name}_pred when variant is traffic-aware")
        forecasts[TRAFFIC_AWARE] = _as_channel_forecast(f"{name}_pred_traffic_aware", traffic_pred, shape, binary)
    expected = set(speed_forecasts)
    if set(forecasts) != expected:
        missing = ", ".join(sorted(expected - set(forecasts)))
        extra = ", ".join(sorted(set(forecasts) - expected))
        raise ValueError(f"{name} predictions must match the speed variants; missing={missing or '-'} extra={extra or '-'}")
    return {variant_name: forecasts[variant_name] for variant_name in VARIANTS if variant_name in forecasts}


def _as_channel_forecast(name: str, values, shape: tuple[int, int], binary: bool) -> np.ndarray:
    if binary or name.startswith("gear") or name.startswith("brake"):
        return _as_labels(name, values, shape, binary=binary)
    array = _as_float_2d(name, values, shape)
    _require_finite(name, array)
    return array


def _stage_b_metrics(continuous, brake, gear, variant_name: str, indices: list[int], step: int | None) -> dict:
    metrics = {}
    for name, channel in continuous.items():
        if channel is None:
            continue
        block = _error_block(
            _select(channel["truth"], indices, step),
            _select(channel["forecasts"][variant_name], indices, step),
            _select(channel["persistence"], indices, step),
            _select(channel["linear"], indices, step),
        )
        metrics.update({f"{name}_{key}": value for key, value in block.items()})
    if brake is not None:
        metrics.update(_prefixed_binary("brake_", brake["truth"], brake["forecasts"][variant_name], indices, step))
        metrics.update(_prefixed_binary("brake_persistence_", brake["truth"], brake["persistence"], indices, step))
    if gear is not None:
        metrics.update(_prefixed_gear("gear_", gear["truth"], gear["forecasts"][variant_name], indices, step))
        metrics.update(_prefixed_gear("gear_persistence_", gear["truth"], gear["persistence"], indices, step))
    return metrics


def _prefixed_binary(prefix: str, truth, predicted, indices, step) -> dict:
    counts = _binary_counts(_select(truth, indices, step), _select(predicted, indices, step))
    renamed = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "tp": "tp",
        "fp": "fp",
        "fn": "fn",
        "tn": "tn",
        "n_true_on": "n_true_on",
        "n_true_off": "n_true_off",
        "n_pred_on": "n_pred_on",
        "n_pred_off": "n_pred_off",
    }
    return {f"{prefix}{renamed[key]}": value for key, value in counts.items()}


def _prefixed_gear(prefix: str, truth, predicted, indices, step) -> dict:
    accuracy, n_correct, n_total, confusion = _gear_counts(
        _select(truth, indices, step),
        _select(predicted, indices, step),
    )
    return {
        f"{prefix}accuracy": accuracy,
        f"{prefix}n_correct": n_correct,
        f"{prefix}n_total": n_total,
        f"{prefix}confusion": confusion,
    }


def _binary_counts(actual: np.ndarray, predicted: np.ndarray) -> dict:
    truth = np.asarray(actual).reshape(-1)
    forecast = np.asarray(predicted).reshape(-1)
    tp = int(np.sum((truth == 1) & (forecast == 1)))
    fp = int(np.sum((truth == 0) & (forecast == 1)))
    fn = int(np.sum((truth == 1) & (forecast == 0)))
    tn = int(np.sum((truth == 0) & (forecast == 0)))
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    if precision is None or recall is None or precision + recall == 0:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_true_on": tp + fn,
        "n_true_off": tn + fp,
        "n_pred_on": tp + fp,
        "n_pred_off": tn + fn,
    }


def _gear_counts(actual: np.ndarray, predicted: np.ndarray):
    truth = np.asarray(actual).reshape(-1)
    forecast = np.asarray(predicted).reshape(-1)
    n_total = int(truth.size)
    n_correct = int(np.sum(truth == forecast))
    accuracy = None if n_total == 0 else n_correct / n_total
    counts: dict[tuple[int, int], int] = {}
    for true_gear, pred_gear in zip(truth.tolist(), forecast.tolist()):
        key = (int(true_gear), int(pred_gear))
        counts[key] = counts.get(key, 0) + 1
    confusion = tuple((true_gear, pred_gear, counts[(true_gear, pred_gear)]) for true_gear, pred_gear in sorted(counts))
    return accuracy, n_correct, n_total, confusion


def _select(array: np.ndarray, indices: list[int], step: int | None) -> np.ndarray:
    chosen = array[indices]
    if step is None:
        return chosen
    return chosen[:, step]


def _require_finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values")


def _labels(name: str, values, n_examples: int) -> list[str]:
    labels = [str(value) for value in np.asarray(list(values)).reshape(-1).tolist()]
    if len(labels) != n_examples:
        raise ValueError(f"{name} must have length {n_examples}, got {len(labels)}")
    if any(not label.strip() for label in labels):
        raise ValueError(f"{name} labels must be non-empty")
    return labels


def _horizon_specs(n_steps: int, sample_rate_hz: float, secondary_horizon_s: float | None) -> list[tuple[str, int | None]]:
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    specs: list[tuple[str, int | None]] = [("full", None)]
    requested = list(POINT_HORIZONS_S)
    if secondary_horizon_s is not None:
        requested.append(float(secondary_horizon_s))
    for seconds in requested:
        index = _horizon_index(seconds, n_steps, sample_rate_hz)
        label = f"{seconds:g}s"
        if any(name == label for name, _step in specs):
            raise ValueError(f"Horizon {label} is already reported")
        specs.append((label, index))
    return specs


def _horizon_index(seconds: float, n_steps: int, sample_rate_hz: float) -> int:
    if seconds <= 0:
        raise ValueError("horizon seconds must be positive")
    index = int(round(seconds * sample_rate_hz)) - 1
    if index < 0 or index >= n_steps:
        raise ValueError(
            f"Horizon {seconds:g}s is not one of the {n_steps} forecast steps at {sample_rate_hz:g} Hz."
        )
    landed = (index + 1) / sample_rate_hz
    if abs(landed - seconds) > 1e-6:
        raise ValueError(
            f"Horizon {seconds:g}s does not land on a {sample_rate_hz:g} Hz step "
            f"(nearest step is {landed:g}s)."
        )
    return index


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - predicted)))


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _error_block(actual, predicted, persistence, linear) -> dict[str, float]:
    return {
        "mae": _mae(actual, predicted),
        "rmse": _rmse(actual, predicted),
        "persistence_mae": _mae(actual, persistence),
        "persistence_rmse": _rmse(actual, persistence),
        "linear_mae": _mae(actual, linear),
        "linear_rmse": _rmse(actual, linear),
    }


def _window_metrics(actual, predicted, persistence, linear, indices, step) -> dict[str, float | int]:
    block = _error_block(
        _select(actual, indices, step),
        _select(predicted, indices, step),
        _select(persistence, indices, step),
        _select(linear, indices, step),
    )
    block["n_examples"] = len(indices)
    return block


def _improvement(persistence_mae: float, mae: float) -> dict[str, float | None]:
    delta = persistence_mae - mae
    if persistence_mae == 0:
        relative = 0.0 if mae == 0 else None
    else:
        relative = delta / persistence_mae
    return {
        "mae_improvement_vs_persistence": delta,
        "mae_relative_improvement_vs_persistence": relative,
    }


def _macro(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("cannot aggregate an empty set of rows")
    averaged: dict = {}
    for key in AVERAGED_KEYS:
        if key not in rows[0]:
            continue
        values = [row[key] for row in rows]
        if any(value is None for value in values):
            averaged[key] = None
        else:
            averaged[key] = float(np.mean(np.asarray(values, dtype=np.float64)))
    if "mae" in averaged and "persistence_mae" in averaged:
        averaged.update(_improvement(averaged["persistence_mae"], averaged["mae"]))
    for key in SUMMED_KEYS:
        if key not in rows[0]:
            continue
        averaged[key] = int(sum(row[key] for row in rows))
    if "gear_confusion" in rows[0]:
        averaged["gear_confusion"] = _sum_confusions([row["gear_confusion"] for row in rows])
    if "gear_persistence_confusion" in rows[0]:
        averaged["gear_persistence_confusion"] = _sum_confusions(
            [row["gear_persistence_confusion"] for row in rows]
        )
    averaged["n_sessions"] = int(sum(row.get("n_sessions", 1) for row in rows))
    return averaged


def _sum_confusions(items: list[tuple]) -> tuple:
    totals: dict[tuple[int, int], int] = {}
    for item in items:
        for true_gear, pred_gear, count in item:
            key = (int(true_gear), int(pred_gear))
            totals[key] = totals.get(key, 0) + int(count)
    return tuple((true_gear, pred_gear, totals[(true_gear, pred_gear)]) for true_gear, pred_gear in sorted(totals))


def _as_float_2d(name: str, values, shape: tuple[int, int] | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-dimensional array")
    if shape is not None and array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match {shape}")
    return array


def _as_labels(name: str, values, shape: tuple[int, int], binary: bool) -> np.ndarray:
    array = np.asarray(values)
    if array.shape != shape:
        raise ValueError(f"{name} shape {array.shape} does not match {shape}")
    numeric = np.asarray(array, dtype=np.float64)
    _require_finite(name, numeric)
    if binary:
        if not np.isin(numeric, (0.0, 1.0)).all():
            raise ValueError(f"{name} must be binary 0/1")
        return numeric.astype(np.int64)
    rounded = np.rint(numeric)
    if not np.all(rounded == numeric) or np.any(rounded < 0):
        raise ValueError(f"{name} must be non-negative integer gear values")
    return rounded.astype(np.int64)


def _as_state(name: str, values, n_examples: int, binary: bool) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        if array.shape != (n_examples,):
            raise ValueError(f"{name} must have length {n_examples}")
    elif array.ndim == 2:
        if array.shape[0] != n_examples or array.shape[1] < 1:
            raise ValueError(f"{name} must have shape ({n_examples}, timesteps)")
    else:
        raise ValueError(f"{name} must have shape ({n_examples},) or ({n_examples}, timesteps)")
    numeric = np.asarray(array, dtype=np.float64)
    _require_finite(name, numeric)
    if binary:
        if not np.isin(numeric, (0.0, 1.0)).all():
            raise ValueError(f"{name} must be binary 0/1")
    else:
        rounded = np.rint(numeric)
        if not np.all(rounded == numeric) or np.any(rounded < 0):
            raise ValueError(f"{name} must be non-negative integer gear values")
    return array


def _circuit_axis(present: list[str]) -> list[str]:
    extras = [circuit for circuit in present if circuit not in CANONICAL_CIRCUITS]
    return list(CANONICAL_CIRCUITS) + list(dict.fromkeys(extras))


def _matrix_filename(kind: str, seed, multiple: bool) -> str:
    if multiple:
        return f"error_matrix_{kind}_seed_{seed}.csv"
    return f"error_matrix_{kind}.csv"


def _write_wide_matrix(path: Path, rows: list[dict], value_key: str) -> None:
    present = [row["training_circuit"] for row in rows]
    present += [row["test_circuit"] for row in rows]
    circuits = _circuit_axis(present)
    lookup = {(row["training_circuit"], row["test_circuit"]): row[value_key] for row in rows}
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["training_circuit", *circuits])
        for training in circuits:
            writer.writerow(
                [
                    training,
                    *[
                        "" if (training, test) not in lookup else _format(lookup[(training, test)])
                        for test in circuits
                    ],
                ]
            )


def _columns_for(base: tuple[str, ...], rows: list[dict]) -> tuple[str, ...]:
    extras = [column for column in OPTIONAL_COLUMNS if any(column in row for row in rows)]
    if not extras:
        return base
    tail_candidates = ("n_weekends", "n_sessions", "n_examples")
    tail = tuple(column for column in tail_candidates if column in base)
    head = tuple(column for column in base if column not in tail)
    return head + tuple(extras) + tail


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
            lineterminator="\n",
            extrasaction="ignore",
            restval="",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _format(row.get(column)) for column in columns})


def _format(value) -> str:
    if value is None:
        return ""
    if isinstance(value, tuple):
        return ";".join(f"{truth}:{pred}:{count}" for truth, pred, count in value)
    if isinstance(value, float):
        return f"{value:.10g}"
    if isinstance(value, np.floating):
        return f"{float(value):.10g}"
    return str(value)


def _ramp_history(last_speed: float, slope_per_second: float, n_times: int = 40, sample_rate_hz: float = 4.0) -> np.ndarray:
    times = (np.arange(n_times) - (n_times - 1)) / sample_rate_hz
    return last_speed + slope_per_second * times


def _ramp_future(last_speed: float, slope_per_second: float, n_steps: int, sample_rate_hz: float = 4.0) -> np.ndarray:
    future_times = (np.arange(n_steps) + 1) / sample_rate_hz
    return last_speed + slope_per_second * future_times


if __name__ == "__main__":
    raise SystemExit(main())
