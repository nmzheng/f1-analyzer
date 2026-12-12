"""Hand-checked forecasting windows. No FastF1 session is loaded.

Numbers below are the samples on the 4 Hz grid, not a fit. Float checks
use pytest.approx with abs=1e-6. Rejection counts are exact.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.f1_forecasting.model import DRIVER_ONLY_CHANNELS, TRAFFIC_AWARE_CHANNELS
from src.f1_forecasting.train import synthetic_smoke_laps
from src.f1_forecasting.windows import build_windows

_NO_REJECTIONS = {"gap": 0, "pit": 0, "traffic_identity": 0, "missing": 0}


def _times(duration_s: float) -> np.ndarray:
    n_samples = int(round(duration_s * 4)) + 1
    return np.arange(n_samples, dtype=np.float64) / 4.0


def _one_window_time() -> np.ndarray:
    # 48 samples, t = 0, 0.25, ..., 11.75. One candidate cutoff at 9.75 s.
    return np.arange(48, dtype=np.float64) / 4.0


def _lap(time, speed, *, lap_progress=0.0, lap=1, weekend="wknd", session="R", driver="VER", **columns):
    count = len(time)
    data = {
        "weekend": np.full(count, weekend),
        "session": np.full(count, session),
        "driver": np.full(count, driver),
        "lap": np.full(count, lap),
        "time": np.asarray(time, dtype=np.float64),
        "speed": np.asarray(speed, dtype=np.float64),
        "throttle": columns.pop("throttle", 50.0),
        "brake": columns.pop("brake", 0.0),
        "rpm": columns.pop("rpm", 9000.0),
        "gear": columns.pop("gear", 4.0),
    }
    if lap_progress is not None:
        data["lap_progress"] = lap_progress
    data.update(columns)
    return pd.DataFrame(data)


def _drop_times(frame: pd.DataFrame, dropped: list[float]) -> pd.DataFrame:
    time = frame["time"].to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    for stamp in dropped:
        keep &= np.abs(time - stamp) > 1e-9
    return frame.loc[keep].reset_index(drop=True)


def _traffic(**overrides):
    count = len(overrides["ahead_speed"])
    columns = {
        "gap_m": np.full(count, 12.0),
        "ahead_speed": overrides["ahead_speed"],
        "relative_speed": np.full(count, 4.0),
        "ahead_throttle": np.full(count, 30.0),
        "ahead_brake": np.zeros(count),
        "ahead_rpm": np.full(count, 11000.0),
        "ahead_gear": np.full(count, 6.0),
        "ahead_valid": np.ones(count),
        "ahead_id": np.array(["VER"] * count, dtype=object),
    }
    columns.update(overrides)
    return columns


def test_first_window_is_the_forty_samples_ending_at_the_cutoff():
    # Index i has speed 100 + i. The cutoff is index 39 (t = 9.75 s).
    # Inputs are 100..139. Targets are 140..147, the next eight samples.
    time = _one_window_time()
    speed = 100.0 + np.arange(len(time))
    frame = _lap(
        time,
        speed,
        lap_progress=time / 20.0,
        weekend="2024-monaco",
        session="R",
        driver="NOR",
        lap=1,
        throttle=50.0,
        brake=0.0,
        rpm=9000.0,
        gear=3.0,
    )
    built = build_windows(frame)

    assert built.inputs.shape == (1, 40, 6)
    assert built.targets.shape == (1, 8)
    assert built.channels == DRIVER_ONLY_CHANNELS
    assert built.rejections == _NO_REJECTIONS
    assert built.inputs[0, :, 0] == pytest.approx(np.arange(100, 140), abs=1e-6)
    assert built.targets[0] == pytest.approx(np.arange(140, 148), abs=1e-6)
    assert built.inputs[0, -1, 0] == pytest.approx(139.0, abs=1e-6)
    assert built.targets[0, 0] == pytest.approx(140.0, abs=1e-6)
    assert built.inputs[0, :, 1] == pytest.approx(50.0, abs=1e-6)
    assert built.inputs[0, :, 2] == pytest.approx(0.0, abs=1e-6)
    assert built.inputs[0, :, 3] == pytest.approx(9000.0, abs=1e-6)
    assert built.inputs[0, :, 4] == pytest.approx(3.0, abs=1e-6)
    assert built.inputs[0, :, 5] == pytest.approx(time[:40] / 20.0, abs=1e-6)
    example = built.example_ids[0]
    assert example.weekend == "2024-monaco"
    assert example.session == "R"
    assert example.driver == "NOR"
    assert example.lap == 1
    assert example.cutoff_time == pytest.approx(9.75, abs=1e-6)


def test_one_second_stride_on_a_thirty_second_lap_keeps_nineteen_windows():
    # 30 s inclusive at 4 Hz is 121 samples, indices 0..120.
    # First cutoff index 39. Last index with 8 samples after it is 112.
    # Stride 4: 39, 43, ..., 111. 111 = 39 + 4 * 18, so 19 windows.
    # Cutoff times are 9.75 s, 10.75 s, ..., 27.75 s.
    time = _times(30.0)
    frame = _lap(time, 100.0 + np.arange(len(time)), lap_progress=time / 30.0)
    built = build_windows(frame)
    cutoffs = [example.cutoff_time for example in built.example_ids]

    assert len(cutoffs) == 19
    assert built.targets.shape == (19, 8)
    assert built.inputs.shape == (19, 40, 6)
    assert built.rejections == _NO_REJECTIONS
    assert cutoffs == pytest.approx(9.75 + np.arange(19), abs=1e-6)
    assert cutoffs[0] == pytest.approx(9.75, abs=1e-6)
    assert cutoffs[-1] == pytest.approx(27.75, abs=1e-6)


def test_gap_over_half_second_drops_stale_windows():
    # Same 30 s lap as the stride test (19 candidates). Samples at
    # 12.25, 12.5, 12.75, 13.0, and 13.25 s are removed. The newest
    # reading before that hole is 12.0 s, and the next reading is 13.5 s.
    # Grid ages: 12.25 → 0.25 s, 12.5 → 0.5 s (kept), 12.75, 13.0, and
    # 13.25 → older than 0.5 s (rejected). A candidate whose 48-step span
    # includes one of those three grid times is dropped.
    # Cutoff indices at or after 43 and at or before 91: 13 windows.
    # Kept cutoff times: 9.75, 23.75, 24.75, 25.75, 26.75, 27.75.
    time = _times(30.0)
    frame = _drop_times(
        _lap(time, 1000.0 + time, lap_progress=0.0),
        [12.25, 12.5, 12.75, 13.0, 13.25],
    )
    built = build_windows(frame)
    cutoffs = [example.cutoff_time for example in built.example_ids]

    assert built.rejections == {
        "gap": 13,
        "pit": 0,
        "traffic_identity": 0,
        "missing": 0,
    }
    assert len(cutoffs) == 6
    assert len(cutoffs) + built.rejections["gap"] == 19
    assert cutoffs == pytest.approx([9.75, 23.75, 24.75, 25.75, 26.75, 27.75], abs=1e-6)
    stale = (12.75, 13.0, 13.25)
    for example, window, target in zip(built.example_ids, built.inputs, built.targets, strict=True):
        start = example.cutoff_time - 9.75
        end = example.cutoff_time + 2.0
        for stamp in stale:
            assert stamp < start - 1e-9 or stamp > end + 1e-9
        for step in range(40):
            grid_time = example.cutoff_time - (39 - step) * 0.25
            source_time = window[step, 0] - 1000.0
            age = grid_time - source_time
            assert age <= 0.5 + 1e-9
            assert age >= -1e-9
            assert window[step, 0] == pytest.approx(1000.0 + grid_time, abs=1e-6)
        for step in range(8):
            grid_time = example.cutoff_time + (step + 1) * 0.25
            source_time = target[step] - 1000.0
            age = grid_time - source_time
            assert age <= 0.5 + 1e-9
            assert target[step] == pytest.approx(1000.0 + grid_time, abs=1e-6)


def test_half_second_fill_uses_the_past_reading_not_the_future():
    # Drop t = 2.0 and t = 2.25. The previous reading is t = 1.75.
    # Grid t = 2.25 is exactly 0.5 s old and stays. Its speed and lap
    # progress come from t = 1.75, not from the sentinel at t = 2.5.
    # lap_progress is distance / 500, using that past row's distance.
    time = _one_window_time()
    speed = 1000.0 + time
    distance = 100.0 * time
    at_future = np.abs(time - 2.5) < 1e-9
    speed = speed.copy()
    distance = distance.copy()
    speed[at_future] = 7777.0
    distance[at_future] = 99999.0
    frame = _drop_times(
        _lap(time, speed, lap_progress=None, distance=distance),
        [2.0, 2.25],
    )
    built = build_windows(frame, track_length=500.0)
    window = built.inputs[0]
    progress = DRIVER_ONLY_CHANNELS.index("lap_progress")

    assert built.rejections == _NO_REJECTIONS
    assert built.inputs.shape == (1, 40, 6)
    assert window[7, 0] == pytest.approx(1001.75, abs=1e-6)
    assert window[8, 0] == pytest.approx(1001.75, abs=1e-6)
    assert window[9, 0] == pytest.approx(1001.75, abs=1e-6)
    assert 2.25 - (window[9, 0] - 1000.0) == pytest.approx(0.5, abs=1e-6)
    assert window[10, 0] == pytest.approx(7777.0, abs=1e-6)
    assert window[8, progress] == pytest.approx(0.35, abs=1e-6)
    assert window[9, progress] == pytest.approx(0.35, abs=1e-6)
    assert window[10, progress] == pytest.approx(99999.0 / 500.0, abs=1e-6)
    assert window[8, progress] != pytest.approx(99999.0 / 500.0, abs=1e-6)


def test_future_sentinel_after_the_cutoff_stays_out_of_the_input():
    time = _one_window_time()
    speed = 100.0 + np.arange(len(time))
    frame = _lap(time, speed, lap_progress=time / 20.0, throttle=50.0)
    frame.loc[frame["time"] > 9.75, "speed"] = -9999.0
    frame.loc[frame["time"] > 9.75, "throttle"] = 8888.0
    built = build_windows(frame)

    assert built.inputs.shape == (1, 40, 6)
    assert built.rejections == _NO_REJECTIONS
    assert np.all(built.inputs[:, :, 0] != -9999.0)
    assert np.all(built.inputs[:, :, 1] != 8888.0)
    assert built.inputs[0, :, 1] == pytest.approx(50.0, abs=1e-6)
    assert built.inputs[0, -1, 0] == pytest.approx(139.0, abs=1e-6)
    assert built.targets[0, 0] == pytest.approx(-9999.0, abs=1e-6)
    assert built.targets[0] == pytest.approx(-9999.0, abs=1e-6)
    assert built.example_ids[0].cutoff_time == pytest.approx(9.75, abs=1e-6)


def test_two_laps_in_one_session_stay_separate():
    # Lap 1 occupies t = 0..15. Lap 2 starts at t = 15.25 with a different
    # speed. A window that ignored the lap id would mix 111 and 222.
    # Each 15 s lap has 61 samples and 4 windows (cutoffs 39, 43, 47, 51).
    lap1_time = _times(15.0)
    lap2_time = 15.25 + np.arange(61) / 4.0
    laps = pd.concat(
        [
            _lap(lap1_time, np.full(len(lap1_time), 111.0), weekend="2024-silverstone", lap=1),
            _lap(lap2_time, np.full(len(lap2_time), 222.0), weekend="2024-silverstone", lap=2),
        ],
        ignore_index=True,
    )
    built = build_windows(laps)

    assert built.rejections == _NO_REJECTIONS
    assert built.inputs.shape == (8, 40, 6)
    assert [example.lap for example in built.example_ids] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert {example.session for example in built.example_ids} == {"R"}
    assert {example.weekend for example in built.example_ids} == {"2024-silverstone"}
    assert {example.driver for example in built.example_ids} == {"VER"}
    assert built.inputs[:4, :, 0] == pytest.approx(111.0, abs=1e-6)
    assert built.targets[:4] == pytest.approx(111.0, abs=1e-6)
    assert built.inputs[4:, :, 0] == pytest.approx(222.0, abs=1e-6)
    assert built.targets[4:] == pytest.approx(222.0, abs=1e-6)
    assert built.example_ids[0].cutoff_time == pytest.approx(9.75, abs=1e-6)
    assert built.example_ids[4].cutoff_time == pytest.approx(25.0, abs=1e-6)
    assert built.example_ids[4].cutoff_time - 9.75 == pytest.approx(15.25, abs=1e-6)


def test_pit_inside_the_span_rejects_those_windows():
    # 30 s lap, 19 candidates. in_pit is 1 only at t = 2.5 s (index 10).
    # Spans that include index 10 have cutoff indices 39, 43, and 47.
    time = _times(30.0)
    assert time[10] == pytest.approx(2.5, abs=1e-6)
    in_pit = np.zeros(len(time))
    in_pit[10] = 1.0
    built = build_windows(_lap(time, np.full(len(time), 150.0), in_pit=in_pit))
    cutoffs = [example.cutoff_time for example in built.example_ids]

    assert built.rejections == {"gap": 0, "pit": 3, "traffic_identity": 0, "missing": 0}
    assert len(cutoffs) == 16
    assert len(cutoffs) + built.rejections["pit"] == 19
    assert cutoffs[0] == pytest.approx(12.75, abs=1e-6)
    for cutoff in cutoffs:
        assert cutoff - 9.75 > 2.5


def test_traffic_identity_change_inside_history_rejects_the_window():
    # One candidate window, cutoff 9.75 s. VER then HAM inside that history
    # is rejected. The same handoff only after the cutoff is kept, and HAM's
    # sentinel 5555 / gap 99 does not enter the input.
    time = _one_window_time()
    speed = 100.0 + np.arange(len(time))

    def _with_change(change_at: float) -> pd.DataFrame:
        before = time < change_at
        ahead_speed = np.where(before, 200.0, 5555.0)
        return _lap(
            time,
            speed,
            lap_progress=time / 20.0,
            **_traffic(
                ahead_speed=ahead_speed,
                gap_m=np.where(before, 12.0, 99.0),
                ahead_id=np.where(before, "VER", "HAM"),
            ),
        )

    rejected = build_windows(_with_change(5.0))
    assert rejected.rejections == {
        "gap": 0,
        "pit": 0,
        "traffic_identity": 1,
        "missing": 0,
    }
    assert rejected.inputs.shape == (0, 40, 14)
    assert rejected.targets.shape == (0, 8)
    assert rejected.example_ids == ()

    kept = build_windows(_with_change(10.0))
    assert kept.rejections == _NO_REJECTIONS
    assert kept.inputs.shape == (1, 40, 14)
    assert kept.channels == TRAFFIC_AWARE_CHANNELS
    ahead_speed = TRAFFIC_AWARE_CHANNELS.index("car_ahead_speed")
    distance = TRAFFIC_AWARE_CHANNELS.index("distance_to_car_ahead")
    assert kept.inputs[0, :, ahead_speed] == pytest.approx(200.0, abs=1e-6)
    assert kept.inputs[0, :, distance] == pytest.approx(12.0, abs=1e-6)
    assert np.all(kept.inputs != 5555.0)
    assert np.all(kept.inputs != 99.0)


def test_invalid_ahead_zeros_traffic_channels_and_keeps_the_window():
    # Last 10 input steps have ahead_valid 0, gap 0, and a leftover ahead
    # speed of 321. Those steps are stored as zeros with the flag at 0.
    # A different ahead_id on those invalid steps does not reject the window.
    time = _one_window_time()
    valid = np.ones(len(time))
    valid[30:40] = 0.0
    gap = np.full(len(time), 18.0)
    gap[30:40] = 0.0
    ahead_speed = np.full(len(time), 140.0)
    ahead_speed[30:40] = 321.0
    ahead_id = np.array(["VER"] * len(time), dtype=object)
    ahead_id[30:40] = "HAM"
    frame = _lap(
        time,
        100.0 + np.arange(len(time)),
        lap_progress=time / 20.0,
        **_traffic(ahead_speed=ahead_speed, gap_m=gap, ahead_valid=valid, ahead_id=ahead_id),
    )
    built = build_windows(frame)
    window = built.inputs[0]
    distance = TRAFFIC_AWARE_CHANNELS.index("distance_to_car_ahead")
    ahead = TRAFFIC_AWARE_CHANNELS.index("car_ahead_speed")
    relative = TRAFFIC_AWARE_CHANNELS.index("relative_speed")
    flag = TRAFFIC_AWARE_CHANNELS.index("car_ahead_valid")

    assert built.rejections == _NO_REJECTIONS
    assert built.inputs.shape == (1, 40, 14)
    assert built.targets.shape == (1, 8)
    assert window[:30, distance] == pytest.approx(18.0, abs=1e-6)
    assert window[:30, ahead] == pytest.approx(140.0, abs=1e-6)
    assert window[:30, relative] == pytest.approx(4.0, abs=1e-6)
    assert window[:30, flag] == pytest.approx(1.0, abs=1e-6)
    assert window[30:, distance:] == pytest.approx(0.0, abs=1e-6)
    assert window[30:, flag] == pytest.approx(0.0, abs=1e-6)
    assert not np.any(window == 321.0)
    assert window[:, 0] == pytest.approx(100.0 + np.arange(40), abs=1e-6)


def test_shapes_match_the_speed_model():
    time = _one_window_time()
    speed = np.full(len(time), 120.0)
    driver = build_windows(_lap(time, speed))
    traffic = build_windows(_lap(time, speed, **_traffic(ahead_speed=np.full(len(time), 110.0))))

    assert driver.inputs.shape == (1, 40, 6)
    assert driver.targets.shape == (1, 8)
    assert driver.channels == (
        "speed",
        "throttle",
        "brake",
        "rpm",
        "gear",
        "lap_progress",
    )
    assert traffic.inputs.shape == (1, 40, 14)
    assert traffic.targets.shape == (1, 8)
    assert traffic.channels == TRAFFIC_AWARE_CHANNELS
    assert len(traffic.channels) == 14


def test_distance_without_a_track_length_is_rejected():
    time = _one_window_time()
    frame = _lap(time, np.arange(len(time)), lap_progress=None, distance=10.0 * np.arange(len(time)))
    with pytest.raises(ValueError, match="track_length"):
        build_windows(frame)


def test_smoke_lap_table_builds_model_windows():
    # Each synthetic lap is 40 s: 161 samples, 29 windows. Two train laps
    # and one val lap → 58 + 29 = 87. Speed rises by 0.5 per sample, so the
    # first target is the cutoff speed plus 0.5.
    driver = build_windows(synthetic_smoke_laps("driver-only", seed=0))
    train = [example for example in driver.example_ids if example.weekend == "synthetic-train"]
    val = [example for example in driver.example_ids if example.weekend == "synthetic-val"]

    assert driver.inputs.shape == (87, 40, 6)
    assert driver.targets.shape == (87, 8)
    assert driver.channels == DRIVER_ONLY_CHANNELS
    assert driver.rejections == _NO_REJECTIONS
    assert len(train) == 58
    assert len(val) == 29
    assert {example.session for example in driver.example_ids} == {"synthetic"}
    assert {example.driver for example in driver.example_ids} == {"SYN"}
    assert np.diff(driver.inputs[:, :, 0], axis=1) == pytest.approx(0.5, abs=1e-6)
    assert driver.targets[:, 0] - driver.inputs[:, -1, 0] == pytest.approx(0.5, abs=1e-6)

    traffic = build_windows(synthetic_smoke_laps("traffic-aware", seed=0))
    assert traffic.inputs.shape == (87, 40, 14)
    assert traffic.targets.shape == (87, 8)
    assert traffic.channels == TRAFFIC_AWARE_CHANNELS
    assert traffic.rejections == _NO_REJECTIONS


def test_identity_codes_agree_with_identity_changes():
    from src.f1_forecasting.windows import _codes_change, _identity_changes, _identity_codes

    ids = np.array(["VER", "VER", None, "HAM", 1, 1.0, "1", float("nan"), "", "LEC"], dtype=object)
    flags = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], dtype=float)
    codes = _identity_codes(ids, flags)
    rng = np.random.default_rng(0)
    for _ in range(500):
        rows = rng.integers(0, len(ids), size=rng.integers(1, 6))
        assert _codes_change(codes[rows]) == _identity_changes(ids[rows], flags[rows])
