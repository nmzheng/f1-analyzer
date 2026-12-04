"""Command-line shim. The implementation lives in :mod:`src.f1_forecasting`."""

from src.f1_forecasting.baselines import (
    linear_extrapolation_forecast,
    persistence_forecast,
    state_persistence_forecast,
)
from src.f1_forecasting.evaluate import (
    CANONICAL_CIRCUITS,
    CELL_COLUMNS,
    DRIVER_ONLY,
    IMPROVEMENT_COLUMNS,
    POINT_HORIZONS_S,
    SESSION_COLUMNS,
    TRAFFIC_AWARE,
    WEEKEND_COLUMNS,
    MetricTables,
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

__all__ = [
    "CANONICAL_CIRCUITS",
    "CELL_COLUMNS",
    "DRIVER_ONLY",
    "IMPROVEMENT_COLUMNS",
    "POINT_HORIZONS_S",
    "SESSION_COLUMNS",
    "TRAFFIC_AWARE",
    "WEEKEND_COLUMNS",
    "MetricTables",
    "collect_predictions",
    "evaluate_run",
    "export_metrics",
    "improvement_rows",
    "linear_extrapolation_forecast",
    "load_predictions",
    "main",
    "matrix_rows",
    "persistence_forecast",
    "save_predictions",
    "state_persistence_forecast",
    "synthetic_silverstone_demo",
]

if __name__ == "__main__":
    raise SystemExit(main())
