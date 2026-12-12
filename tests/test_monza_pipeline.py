"""Monza contract tests with constructed data, never downloaded race data."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.monza.prepare import (MAX_AGE_S, VERSION, backward, file_hash, lap_state,
                               prepare_session, traffic_at, write_json)
from src.monza.prepare import _ordered_samples


def raw_car(dates, speed=180):
    return pd.DataFrame({"Date": dates, "Speed": speed, "Throttle": 80,
                         "Brake": False, "RPM": 10000, "nGear": 6, "Source": "car"})


def fake_session():
    origin = pd.Timestamp("2023-09-03 13:00:00")
    dates = pd.date_range(origin, periods=161, freq="250ms")
    laps = pd.DataFrame([{"LapStartTime": pd.Timedelta(0), "Time": pd.Timedelta(seconds=40),
                         "DriverNumber": "1", "LapNumber": 2, "IsAccurate": True,
                         "FastF1Generated": False, "TrackStatus": "1",
                         "PitInTime": pd.NaT, "PitOutTime": pd.NaT}])
    return SimpleNamespace(
        t0_date=origin, laps=laps,
        car_data={"1": raw_car(dates)},
        pos_data={"1": pd.DataFrame({"Date": dates, "Status": "OnTrack"})},
        weather_data=pd.DataFrame({"Time": pd.to_timedelta([0], unit="s"), "Rainfall": [False]}),
        track_status=pd.DataFrame({"Time": pd.to_timedelta([0], unit="s"), "Status": ["1"]}),
    )


def test_alignment_never_uses_future_or_stale_samples():
    start = pd.Timestamp("2023-09-03")
    samples = pd.DataFrame({"Date": start + pd.to_timedelta([0, 1], unit="s"), "value": [10, 99]})
    query = pd.Series(start + pd.to_timedelta([0.25, 0.75, 1], unit="s"))
    aligned = backward(query, samples, age=MAX_AGE_S)
    assert aligned.value.iloc[0] == 10
    assert pd.isna(aligned.value.iloc[1])
    assert aligned.value.iloc[2] == 99


def test_prepared_timestamp_stream_matches_alignment_with_duplicates_and_stale_rows():
    origin = pd.Timestamp("2023-09-03")
    samples = pd.DataFrame({"Date": origin + pd.to_timedelta([1, 0, 1], unit="s"),
                            "value": [50, 10, 99]})
    query = pd.Series(origin + pd.to_timedelta([0, .25, .75, 1, 1.5], unit="s"))
    normal = backward(query, samples, age=.5)
    prepared = backward(query, _ordered_samples(samples), age=.5, prepared=True)
    pd.testing.assert_frame_equal(normal, prepared)
    assert prepared.value.iloc[-1] == 99
    assert pd.isna(prepared.value.iloc[2])


def test_future_speed_cannot_change_past_distance_and_long_gap_invalidates():
    dates = pd.date_range("2023-09-03", periods=9, freq="250ms")
    raw = raw_car(dates)
    before = lap_state(raw, dates[0], dates[-1])
    raw.loc[raw.Date > dates[4], "Speed"] = 300
    after = lap_state(raw, dates[0], dates[-1])
    np.testing.assert_array_equal(before.distance[:5], after.distance[:5])
    assert before.distance.iloc[4] == pytest.approx(50)  # 180 km/h for one second
    broken = lap_state(raw.iloc[[0, 1, 5, 6]], dates[0], dates[-1])
    assert broken.distance.iloc[2:].isna().all()


def test_car_ahead_uses_track_gap_and_current_telemetry_not_race_order():
    dates = pd.Series(pd.date_range("2023-09-03", periods=2, freq="250ms"))
    own = pd.DataFrame({"Date": dates, "distance": [100, 110], "speed": 200, "on_track": True})
    ahead = raw_car(dates, speed=[210, 220]).rename(columns={
        "Speed": "speed", "Throttle": "throttle", "Brake": "brake", "RPM": "rpm", "nGear": "gear"})
    ahead["distance"] = [130, 145]
    ahead["on_track"] = True
    behind = ahead.assign(distance=[90, 100])
    result = traffic_at(own, {"16": ahead, "2": behind}, "1")
    assert result.ahead_id.tolist() == ["16", "16"]
    assert result.gap_m.tolist() == [30, 35]
    assert result.relative_speed.tolist() == [10, 20]
    ahead.loc[1, "on_track"] = False
    # Missing/pit/off-track observations never become a valid zero-metre gap.
    missing = traffic_at(own, {"16": ahead.iloc[[1]]}, "1")
    assert missing.ahead_valid.tolist() == [0, 0]


def test_preparation_rejects_unknown_weather_and_filters_bad_laps():
    session = fake_session()
    table, audit = prepare_session(session, 2023)
    assert set(table.weekend) == {"2023_monza"}
    assert set(table.split) == {"train"}
    assert audit["eligible_laps"] == 1
    assert table.ahead_valid.eq(0).all()
    session.weather_data = session.weather_data.iloc[:0]
    with pytest.raises(ValueError, match="no usable laps"):
        prepare_session(session, 2023)
    session = fake_session()
    session.laps["TrackStatus"] = "12"
    with pytest.raises(ValueError, match="no usable laps"):
        prepare_session(session, 2023)


def test_prepare_command_writes_audited_data_without_overwriting(tmp_path, monkeypatch):
    import json
    import sys
    import src.monza.prepare as prepare

    session = fake_session()
    session.load = lambda **kwargs: None
    fake_fastf1 = SimpleNamespace(
        __version__="constructed-test-fixture",
        Cache=SimpleNamespace(configure=lambda **kwargs: None),
        get_session=lambda year, event, kind: session,
    )
    monkeypatch.setitem(sys.modules, "fastf1", fake_fastf1)
    monkeypatch.setattr(prepare, "DATA", tmp_path / "data")
    monkeypatch.setattr(prepare, "RESULTS", tmp_path / "results")
    assert prepare.main(["--years", "2023"]) == 0
    path = tmp_path / "data" / "2023.csv"
    audit = json.loads((tmp_path / "results" / "audit_2023.json").read_text())
    assert audit["data_sha256"] == file_hash(path)
    assert audit["fastf1_version"] == "constructed-test-fixture"
    with pytest.raises(FileExistsError, match="overwrite"):
        prepare.main(["--years", "2023"])


def test_paired_windows_have_identical_examples_and_targets():
    from src.monza.train import paired_windows

    frame, _ = prepare_session(fake_session(), 2023)
    # A car change within some histories must affect both variants identically.
    frame.loc[:60, "ahead_valid"] = 1
    frame.loc[:40, "ahead_id"] = "16"
    frame.loc[41:60, "ahead_id"] = "4"
    driver, traffic = paired_windows(frame)
    assert driver.example_ids == traffic.example_ids
    np.testing.assert_array_equal(driver.targets, traffic.targets)
    np.testing.assert_array_equal(driver.inputs, traffic.inputs[:, :, :6])
    assert traffic.rejections["traffic_identity"] > 0


def test_partition_rejects_audit_mismatch_and_wrong_weekend(tmp_path, monkeypatch):
    import src.monza.train as train

    monkeypatch.setattr(train, "DATA", tmp_path)
    monkeypatch.setattr(train, "RESULTS", tmp_path)
    frame, _ = prepare_session(fake_session(), 2024)
    path = tmp_path / "2024.csv"
    frame.to_csv(path, index=False)
    audit = {"status": "ok", "source": "FastF1", "preparation_version": VERSION,
             "data_sha256": file_hash(path)}
    write_json(tmp_path / "audit_2024.json", audit)
    valid, _ = train.read_partition("val")
    assert valid.weekend.eq("2024_monza").all()
    frame["weekend"] = "2023_monza"
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="audit"):
        train.read_partition("val")
    audit["data_sha256"] = file_hash(path)
    write_json(tmp_path / "audit_2024.json", audit)
    with pytest.raises(ValueError, match="identifiers"):
        train.read_partition("val")


def test_real_training_adapter_saves_and_reloads_checkpoint(tmp_path):
    from src.f1_forecasting.model import load_forecaster
    from src.f1_forecasting.train import train_speed_model
    from src.monza.train import paired_windows

    frame, _ = prepare_session(fake_session(), 2023)
    train, _ = paired_windows(frame)
    val_frame, _ = prepare_session(fake_session(), 2024)
    val_frame["speed"] += 20
    val, _ = paired_windows(val_frame)
    result = train_speed_model(train.inputs[:4], train.targets[:4], val.inputs[:2],
                               val.targets[:2], checkpoint_path=tmp_path / "model.pt",
                               circuit="Monza", synthetic=False, max_epochs=1)
    reloaded = load_forecaster(result.checkpoint_path)
    assert not reloaded.synthetic
    assert reloaded.circuit == "Monza"
    assert reloaded.input_scaler.mean[0] == pytest.approx(180)
    np.testing.assert_allclose(reloaded.predict(val.inputs[:2]),
                               result.forecaster.predict(val.inputs[:2]))


def test_full_monza_commands_on_constructed_data(tmp_path, monkeypatch):
    import json
    import src.monza.train as train
    import src.monza.evaluate as evaluate

    data, results, checkpoints = (tmp_path / name for name in ("data", "results", "checkpoints"))
    data.mkdir()
    results.mkdir()
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    for module in (train, evaluate):
        monkeypatch.setattr(module, "RESULTS", results)
        monkeypatch.setattr(module, "CHECKPOINTS", checkpoints)
    monkeypatch.setattr(train, "DATA", data)
    for year in (2022, 2023, 2024, 2025):
        frame, _ = prepare_session(fake_session(), year)
        path = data / f"{year}.csv"
        frame.to_csv(path, index=False)
        # These are constructed fixtures, marked recorded only inside this
        # temporary integration test to exercise the production command guards.
        write_json(results / f"audit_{year}.json", {
            "status": "ok", "source": "FastF1", "preparation_version": VERSION,
            "data_sha256": file_hash(path),
        })
    assert train.main(["--run", "fixture", "--max-epochs", "1"]) == 0
    run = json.loads((results / "fixture" / "run.json").read_text())
    assert set(run["data_sha256"]) == {"2022", "2023", "2024"}
    assert run["training_complete"]
    assert evaluate.main(["--run", "fixture"]) == 0
    report = json.loads((results / "fixture" / "test" / "metrics.json").read_text())
    assert set(report["data_sha256"]) == {"2025"}
    assert report["metrics"]["persistence"]["mae_kmh"] == 0
    assert (results / "fixture" / "test" / "example.png").stat().st_size > 0
    with pytest.raises(FileExistsError, match="already exists"):
        evaluate.main(["--run", "fixture"])
