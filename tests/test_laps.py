"""Lap-table rows and the train/validation season cut.

These tests do not load a FastF1 session and do not score the test year.
"""

import numpy as np
import pandas as pd
import pytest

from src.f1_forecasting.laps import (
    lap_distance_m,
    lap_rows,
    refuse_test_season,
    training_seasons,
)
from src.f1_forecasting.train import main


def test_distance_uses_earlier_samples_only():
    time_s = np.array([10.2, 10.4])
    speed = np.array([36.0, 72.0])
    distance = lap_distance_m(time_s, speed, lap_start_s=10.0)
    assert distance[0] == pytest.approx(2.0)
    assert distance[1] == pytest.approx(6.0)

    later_changed = lap_distance_m(time_s, np.array([36.0, 0.0]), lap_start_s=10.0)
    assert later_changed[0] == pytest.approx(distance[0])
    assert later_changed[1] == pytest.approx(2.0)


def test_lap_rows_divide_by_the_published_length():
    telemetry = pd.DataFrame(
        {
            "SessionTime": pd.to_timedelta([0.2, 0.4], unit="s"),
            "Speed": [36.0, 72.0],
            "Throttle": [50.0, 60.0],
            "Brake": [False, True],
            "RPM": [8000.0, 9000.0],
            "nGear": [3, 4],
        }
    )
    frame = lap_rows(
        telemetry,
        weekend="2023_silverstone",
        session="R",
        driver="VER",
        lap=1,
        lap_start_s=0.0,
        track_length_m=5891.0,
    )
    assert list(frame["driver"]) == ["VER", "VER"]
    assert frame["brake"].tolist() == [0.0, 1.0]
    assert frame["distance"].tolist() == pytest.approx([2.0, 6.0])
    assert frame["distance"].iloc[0] / 5891.0 != pytest.approx(1.0)
    progress = frame["distance"] / frame["track_length"]
    assert progress.iloc[0] == pytest.approx(2.0 / 5891.0)
    assert progress.iloc[-1] != pytest.approx(1.0)


def test_training_seasons_leave_out_the_test_year():
    train, val = training_seasons()
    assert train == (2022, 2023)
    assert val == (2024,)
    assert 2025 not in train + val
    with pytest.raises(ValueError, match="held-out test season"):
        refuse_test_season(2025)


def test_cli_requires_smoke_or_circuit():
    with pytest.raises(SystemExit):
        main([])


def test_parser_accepts_recorded_traffic_aware():
    """Parsing does not load FastF1. Recorded traffic-aware is a real variant."""

    from src.f1_forecasting.train import build_parser

    args = build_parser().parse_args(
        ["--circuit", "Silverstone", "--variant", "traffic-aware", "--seed", "0"]
    )
    assert args.circuit == "Silverstone"
    assert args.variant == "traffic-aware"
    assert args.seed == 0
    assert args.smoke is False
