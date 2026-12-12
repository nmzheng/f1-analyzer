"""Stage 4 freeze, verification, test-season gate and extra metric tables.

No FastF1 session is loaded. Checkpoints are untrained networks in a
temporary directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.f1_forecasting import final_evaluate as fe
from src.f1_forecasting.laps import FrozenTestAccess, refuse_test_season
from src.f1_forecasting.model import (
    MODEL_DEFINITION_VERSION,
    TRAFFIC_AWARE_CHANNELS,
    ChannelScaler,
    Forecaster,
    SpeedScaler,
    build_speed_lstm,
    channels_for_variant,
    save_checkpoint,
)


def _checkpoint(path: Path, circuit: str, variant: str, seed: int = 0, **record) -> None:
    rng = np.random.default_rng(seed)
    channels = channels_for_variant(variant)
    forecaster = Forecaster(
        model=build_speed_lstm(variant, seed=seed),
        input_scaler=ChannelScaler.fit(rng.normal(size=(4, 40, len(channels)))),
        target_scaler=SpeedScaler.fit(rng.normal(200, 30, size=(4, 8))),
        feature_order=channels,
        variant=variant,
        model_definition_version=MODEL_DEFINITION_VERSION,
        synthetic=False,
        circuit=circuit,
        data="recorded",
    )
    save_checkpoint(path, forecaster, {"seed": seed, "data": "recorded", **record})


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    (tmp_path / "src" / "pkg" / "code.py").write_text("X = 1\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "bahrain.yaml").write_text("circuit: Bahrain\n")
    (tmp_path / "requirements.txt").write_text("numpy==2.4.1\n")
    for circuit in ("bahrain", "monza"):
        for variant in fe.VARIANTS:
            _checkpoint(tmp_path / "checkpoints" / f"{circuit}_{variant}_seed0.pt", circuit.title(), variant)
    return tmp_path


def _freeze(repo: Path, **kwargs) -> Path:
    options = {"row_seeds": [0], "columns": [("Monza", 0)], "root": repo, "record_git": False}
    options.update(kwargs)
    return fe.write_freeze("Bahrain", **options)


def test_freeze_records_jobs_hashes_and_settings(repo: Path):
    path = _freeze(repo)
    freeze = json.loads(path.read_text())
    assert path == repo / "results" / "bahrain" / "stage4_freeze.json"
    assert freeze["test_season"] == 2025
    assert freeze["test_data_read_before_freeze"] is False
    row, column = freeze["jobs"]
    assert row["role"] == "row" and row["test_circuits"] == ["Monza", "Monaco", "Silverstone", "Bahrain"]
    assert column["role"] == "column" and column["training_circuit"] == "Monza" and column["test_circuits"] == ["Bahrain"]
    assert column["output_dir"] == "results/bahrain/test_column"
    assert set(freeze["source_sha256"]) == {"src/pkg/code.py", "configs/bahrain.yaml", "requirements.txt"}
    assert freeze["settings"]["forecast_steps"] == 8 and freeze["settings"]["traffic_group_gaps_s"] == [1.0, 2.0]
    assert fe.verify_freeze(path, repo)["freeze"] == freeze


def test_freeze_reads_no_race(repo: Path, monkeypatch):
    import fastf1

    def forbidden(*args, **kwargs):
        raise AssertionError("the freeze must not load a session")

    monkeypatch.setattr(fastf1, "get_session", forbidden)
    _freeze(repo)


def test_verify_rejects_changed_new_or_removed_source(repo: Path):
    path = _freeze(repo)
    (repo / "src" / "pkg" / "code.py").write_text("X = 2\n")
    with pytest.raises(ValueError, match="src/pkg/code.py"):
        fe.verify_freeze(path, repo)
    (repo / "src" / "pkg" / "code.py").write_text("X = 1\n")
    fe.verify_freeze(path, repo)
    (repo / "src" / "pkg" / "extra.py").write_text("")
    with pytest.raises(ValueError, match="extra.py"):
        fe.verify_freeze(path, repo)


def test_verify_rejects_changed_checkpoint(repo: Path):
    path = _freeze(repo)
    _checkpoint(repo / "checkpoints" / "monza_traffic-aware_seed0.pt", "Monza", fe.TRAFFIC_AWARE, seed=0, note="retrained")
    with pytest.raises(ValueError, match="monza_traffic-aware_seed0.pt"):
        fe.verify_freeze(path, repo)


def test_freeze_is_not_replaced_silently_and_amendments_are_kept(repo: Path):
    path = _freeze(repo)
    first_sha = fe._sha256(path)
    with pytest.raises(FileExistsError):
        _freeze(repo)
    (repo / "results" / "bahrain" / "test").mkdir(parents=True)
    (repo / "results" / "bahrain" / "test" / "stage4_run.json").write_text("{}")
    _freeze(repo, columns=[], amend="drop Monza column")
    freeze = json.loads(path.read_text())
    (amendment,) = freeze["amendments"]
    assert amendment["reason"] == "drop Monza column"
    assert amendment["replaced_freeze_sha256"] == first_sha
    assert amendment["test_results_existed_when_replaced"] is True
    assert freeze["test_data_read_before_freeze"] is True
    assert amendment["checkpoints_unchanged"] is False  # the Monza column was dropped
    assert [job["role"] for job in freeze["jobs"]] == ["row"]


def test_freeze_rejects_bad_jobs(repo: Path):
    with pytest.raises(ValueError, match="owner's own"):
        _freeze(repo, columns=[("Bahrain", 0)])
    with pytest.raises(FileNotFoundError):
        _freeze(repo, columns=[("Monaco", 0)])
    _checkpoint(repo / "checkpoints" / "monza_driver-only_seed0.pt", "Monza", fe.DRIVER_ONLY, test_scored=True)
    with pytest.raises(ValueError, match="already seen the test season"):
        _freeze(repo)


def test_test_season_needs_a_verified_freeze(repo: Path):
    with pytest.raises(ValueError, match="held-out test season"):
        refuse_test_season(2025)
    refuse_test_season(2024)
    with pytest.raises(FileNotFoundError):
        refuse_test_season(2025, FrozenTestAccess(str(repo / "results" / "bahrain" / "stage4_freeze.json"), "x"))
    path = _freeze(repo)
    with pytest.raises(ValueError, match="changed after it was verified"):
        refuse_test_season(2025, FrozenTestAccess(str(path), "0" * 64))
    refuse_test_season(2025, FrozenTestAccess(str(path), fe._sha256(path)))
    (repo / "configs" / "bahrain.yaml").write_text("circuit: Bahrain\nseed: 1\n")
    with pytest.raises(ValueError, match="configs/bahrain.yaml"):
        refuse_test_season(2025, FrozenTestAccess(str(path), fe._sha256(path)))


def test_traffic_groups_use_the_time_gap_at_the_cutoff():
    channels = TRAFFIC_AWARE_CHANNELS
    inputs = np.zeros((5, 40, len(channels)))
    speed, gap, valid = (channels.index(n) for n in ("speed", "distance_to_car_ahead", "car_ahead_valid"))
    inputs[:, -1, speed] = 180.0  # 50 m/s
    inputs[:, -1, gap] = [40.0, 50.0, 90.0, 300.0, 0.0]
    inputs[:, -1, valid] = [1, 1, 1, 1, 0]
    inputs[:, 0, gap] = 1.0  # an earlier step does not decide the group
    labels = fe.traffic_groups(inputs, channels)
    assert labels.tolist() == ["close", "close", "intermediate", "clear_air", "clear_air"]


def _profile_table(length_m: float = 1000.0, laps: int = 3) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for lap in range(laps):
        distance = np.arange(0.0, length_m, 2.0)
        speed = np.where(distance < length_m / 2, 100.0, 200.0)  # slow half, fast half
        rows.append(pd.DataFrame({"weekend": "w", "driver": "AAA", "lap": lap, "distance": distance, "speed": speed}))
    return pd.concat(rows, ignore_index=True)


def test_speed_profile_is_the_mean_speed_by_lap_distance():
    profile = fe.build_speed_profile(_profile_table())
    assert profile["laps"] == 3 and profile["length_m"] == 1000.0
    assert profile["speed_kmh"][0] == pytest.approx(100.0)
    assert profile["speed_kmh"][-1] == pytest.approx(200.0)


def test_profile_forecasts_step_along_the_profile_and_keep_the_offset():
    profile = fe.build_speed_profile(_profile_table())
    channels = ("speed", "throttle", "brake", "rpm", "gear", "lap_progress")
    inputs = np.zeros((2, 40, len(channels)))
    inputs[:, -1, 0] = [100.0, 90.0]  # observed speed at the cutoff
    inputs[:, -1, 5] = [0.1, 0.1]  # 100 m into a 1000 m lap: slow half
    out = fe.profile_forecasts(profile, inputs, channels, track_length_m=1000.0)
    assert out["track_profile"].shape == (2, 8)
    assert np.allclose(out["track_profile"], 100.0)  # 100 km/h for 2 s covers ~56 m: still slow half
    assert np.allclose(out["track_profile_offset"][1], 90.0)  # 10 km/h below the profile, kept
    inputs[:, -1, 5] = 0.49  # 490 m: crosses into the fast half within the horizon
    crossing = fe.profile_forecasts(profile, inputs, channels, track_length_m=1000.0)["track_profile"][0]
    assert 100.0 <= crossing[0] < 150.0 and crossing[-1] == pytest.approx(200.0)  # bins interpolate between centres
    inputs[:, -1, 5] = 0.999  # wraps into the next lap's slow start
    wrapped = fe.profile_forecasts(profile, inputs, channels, track_length_m=1000.0)["track_profile"][0]
    assert wrapped[-1] == pytest.approx(100.0)


def test_metric_rows_are_per_session_with_skill_and_cells_weight_sessions_equally():
    import pandas as pd

    targets = np.zeros((4, 8))
    model = np.zeros((4, 8))
    model[:3, 0] = 2.0  # session A: three windows, error 2 at the first step
    model[3, 0] = 6.0  # session B: one window, error 6 at the first step
    persistence = np.full((4, 8), 4.0)
    weekends = np.array(["w"] * 4)
    sessions = np.array(["A", "A", "A", "B"])
    identity = {"role": "row", "training_circuit": "Bahrain", "seed": 0, "test_circuit": "Monza"}
    slices = {"all": None, "phase": np.array(["x", "y", "x", "y"])}
    rows = fe.metric_rows(identity, "paired", targets, {"driver-only": model}, {"persistence": persistence},
                          slices, weekends, sessions, with_references=True)
    frame = pd.DataFrame(rows)
    first = frame[(frame.slice == "all") & (frame.horizon == "0.25s") & (frame.forecast == "driver-only")]
    assert first.set_index("session")["mae"].to_dict() == {"A": 2.0, "B": 6.0}
    assert first.set_index("session")["skill_vs_persistence"].to_dict() == {"A": 0.5, "B": -0.5}
    assert set(frame[frame.slice == "phase"].horizon) == {"full"}  # slices get the full horizon only
    reference = frame[frame.forecast == "persistence"]
    assert set(reference.role) == {"reference"} and reference.skill_vs_persistence.isna().all()
    assert len(fe.metric_rows(identity, "paired", targets, {"driver-only": model}, {"persistence": persistence},
                              slices, weekends, sessions, with_references=False)) == (frame.role != "reference").sum()

    cell = fe.cells(frame)
    step1 = cell[(cell.forecast == "driver-only") & (cell.slice == "all") & (cell.horizon == "0.25s")]
    assert step1["mae"].item() == pytest.approx(4.0)  # mean of sessions 2 and 6, not (2*3+6)/4
