"""Car-ahead columns without a FastF1 session.

The ahead car's channels have to come from a sample at or before the ego
time. An unknown car ahead is ahead_valid 0, and the window builder zeros
those channels instead of treating a gap of 0 as a real distance.
"""

import numpy as np
import pandas as pd
import pytest

from src.f1_forecasting.model import DRIVER_ONLY_CHANNELS, TRAFFIC_AWARE_CHANNELS
from src.f1_forecasting.traffic import (
    attach_car_ahead,
    causal_lookup_index,
    map_ahead_identity,
)
from src.f1_forecasting.train import driver_only_inputs
from src.f1_forecasting.windows import build_windows


def _car(times, speeds) -> pd.DataFrame:
    times = np.asarray(times, dtype=np.float64)
    speeds = np.asarray(speeds, dtype=np.float64)
    return pd.DataFrame(
        {
            "time": times,
            "speed": speeds,
            "throttle": np.full(times.shape, 40.0),
            "brake": np.zeros(times.shape),
            "rpm": 8000.0 + speeds,
            "gear": np.full(times.shape, 4.0),
        }
    )


def _ego(times, speed=180.0) -> pd.DataFrame:
    times = np.asarray(times, dtype=np.float64)
    return pd.DataFrame(
        {
            "weekend": "2023_silverstone",
            "session": "R",
            "driver": "NOR",
            "lap": 3,
            "time": times,
            "speed": np.full(times.shape, speed),
            "throttle": np.full(times.shape, 70.0),
            "brake": np.zeros(times.shape),
            "rpm": np.full(times.shape, 11000.0),
            "gear": np.full(times.shape, 7.0),
            "lap_progress": times / 90.0,
        }
    )


def test_lookup_rejects_a_future_sample_and_keeps_the_age_limit():
    samples = np.array([0.0, 1.0])
    # 0.5 s after the first sample, and before the second. The future sample is not used.
    assert causal_lookup_index(samples, np.array([0.5]), 0.5)[0] == 0
    assert causal_lookup_index(samples, np.array([-0.1]), 0.5)[0] == -1
    # Age equal to 0.5 s is kept. Anything older is not.
    assert causal_lookup_index(np.array([0.0]), np.array([0.5]), 0.5)[0] == 0
    assert causal_lookup_index(np.array([0.0]), np.array([0.5 + 1e-6]), 0.5)[0] == -1
    # At an exact sample time, the later sample is not chosen.
    assert causal_lookup_index(samples, np.array([1.0]), 0.5)[0] == 1


def test_ahead_channels_use_the_past_sample_not_the_future_one():
    attached = attach_car_ahead(
        _ego([1.0, 1.2]),
        {"VER": _car([0.9, 1.5], [100.0, 777.0])},
        ahead_id=["VER", "VER"],
        gap_m=[12.0, 12.0],
    )
    assert attached["ahead_valid"].tolist() == [1.0, 1.0]
    assert attached["ahead_speed"].tolist() == pytest.approx([100.0, 100.0])
    assert attached["ahead_id"].tolist() == ["VER", "VER"]
    assert not (attached["ahead_speed"] == 777.0).any()
    assert attached["relative_speed"].tolist() == pytest.approx([80.0, 80.0])

    future_only = attach_car_ahead(
        _ego([1.0]),
        {"VER": _car([1.2], [777.0])},
        ahead_id=["VER"],
        gap_m=[12.0],
    )
    assert future_only["ahead_valid"].iloc[0] == 0.0
    assert np.isnan(future_only["ahead_speed"].iloc[0])
    assert np.isnan(future_only["gap_m"].iloc[0])
    assert future_only["ahead_id"].iloc[0] is None

    stale = attach_car_ahead(
        _ego([2.0]),
        {"VER": _car([1.0], [100.0])},
        ahead_id=["VER"],
        gap_m=[12.0],
    )
    assert stale["ahead_valid"].iloc[0] == 0.0
    assert np.isnan(stale["gap_m"].iloc[0])
    assert np.isnan(stale["ahead_speed"].iloc[0])


def test_unknown_ahead_is_not_a_zero_gap_and_the_window_zeros_it():
    step = np.arange(49)
    times = step / 4.0
    past = np.column_stack((times - 0.05, np.full(times.shape, 50.0)))
    future = np.column_stack((times + 0.05, np.full(times.shape, 777.0)))
    samples = np.vstack((past, future))
    samples = samples[np.argsort(samples[:, 0], kind="mergesort")]
    identities = np.array(["VER"] * len(times), dtype=object)
    identities[34:] = None
    gaps = np.full(len(times), 15.0)
    gaps[34:] = np.nan
    attached = attach_car_ahead(
        _ego(times),
        {"VER": _car(samples[:, 0], samples[:, 1])},
        ahead_id=identities,
        gap_m=gaps,
    )

    known = attached["ahead_valid"] == 1.0
    assert known.to_numpy()[:34].all()
    assert not known.to_numpy()[34:].any()
    assert attached.loc[known, "ahead_speed"].tolist() == pytest.approx([50.0] * int(known.sum()))
    assert not (attached["ahead_speed"] == 777.0).fillna(False).any()
    assert attached.loc[~known, "gap_m"].isna().all()
    assert not (attached.loc[~known, "gap_m"] == 0.0).any()
    unknown_ids = attached.loc[~known, "ahead_id"].tolist()
    assert unknown_ids == [None] * len(unknown_ids)

    built = build_windows(attached)
    assert built.channels == TRAFFIC_AWARE_CHANNELS
    assert built.rejections["traffic_identity"] == 0
    assert built.inputs.shape[0] >= 1
    window = built.inputs[0]
    ahead_speed = TRAFFIC_AWARE_CHANNELS.index("car_ahead_speed")
    gap = TRAFFIC_AWARE_CHANNELS.index("distance_to_car_ahead")
    flag = TRAFFIC_AWARE_CHANNELS.index("car_ahead_valid")
    assert window[:34, ahead_speed] == pytest.approx(50.0)
    assert window[:34, gap] == pytest.approx(15.0)
    assert window[:34, flag] == pytest.approx(1.0)
    assert window[34:, len(DRIVER_ONLY_CHANNELS) :] == pytest.approx(0.0)
    assert not np.any(window == 777.0)
    driver_view = driver_only_inputs(built.inputs, built.channels)
    assert driver_view.shape[-1] == len(DRIVER_ONLY_CHANNELS)
    assert np.array_equal(driver_view, built.inputs[:, :, : len(DRIVER_ONLY_CHANNELS)])


def test_map_ahead_identity_uses_the_other_cars_code():
    codes = {"27": "HUL", "1": "VER"}
    assert map_ahead_identity("27", codes, "NOR") == "HUL"
    assert map_ahead_identity("", codes, "NOR") is None
    assert map_ahead_identity("1", codes, "VER") is None
    assert map_ahead_identity("nan", codes, "NOR") is None
