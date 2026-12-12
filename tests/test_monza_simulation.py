"""Simulation API contracts; no download or trained model required."""

import math

import pytest

from src.monza.simulate import Predictor, validate_window


def payload():
    return {"track": "monza", "window": [[180, 50, 0, 10000, 5, .5] + [0] * 8 for _ in range(40)]}


def test_simulation_requires_full_finite_model_inputs():
    assert len(validate_window(payload())) == 40
    for bad in (None, {}, {"track": "oval", "window": payload()["window"]}):
        with pytest.raises(ValueError):
            validate_window(bad)
    for value in (math.nan, math.inf, True, "180"):
        body = payload()
        body["window"][0][0] = value
        with pytest.raises(ValueError):
            validate_window(body)


def test_simulation_cannot_present_an_unconnected_predictor_as_trained(tmp_path):
    predictor = Predictor(checkpoint_dir=tmp_path)
    assert predictor.models == {}
    with pytest.raises(ValueError, match="No trained model"):
        predictor.predict(payload())
    with pytest.raises(ValueError, match="inside checkpoints"):
        Predictor("../other-circuit")


def test_inference_dispatch_preserves_identical_history_and_feature_order():
    import numpy as np

    seen = {}

    class StubModel:
        def __init__(self, name):
            self.name = name

        def predict(self, values):
            seen[self.name] = values.copy()
            return np.full(8, values[-1, 0])

    predictor = Predictor()
    predictor.models = {name: StubModel(name) for name in ("driver", "traffic")}
    result = predictor.predict(payload())
    assert seen["driver"].shape == (40, 6)
    assert seen["traffic"].shape == (40, 14)
    np.testing.assert_array_equal(seen["driver"], seen["traffic"][:, :6])
    assert result["driver"] == result["traffic"] == [180] * 8
    assert result["input_data"] == "synthetic"


def test_flat_project_checkpoints_adapt_relative_speed_without_mutating_history(tmp_path, monkeypatch):
    import numpy as np
    import src.monza.simulate as simulate
    from types import SimpleNamespace

    seen = {}
    for variant in ("driver-only", "traffic-aware"):
        (tmp_path / f"monza_{variant}_seed0.pt").write_bytes(b"fixture, not actual weights")

    def load(path):
        variant = "driver-only" if "driver-only" in path.name else "traffic-aware"
        def predict(array):
            seen[variant] = array.copy()
            return np.full(8, 180.)
        return SimpleNamespace(synthetic=False, circuit="Monza", variant=variant, predict=predict)

    monkeypatch.setattr(simulate, "_load_forecaster", load)
    predictor = Predictor(checkpoint_dir=tmp_path)
    body = payload()
    body["window"][0][8] = 10
    predictor.predict(body)
    assert predictor.status()["trained"]
    assert predictor.relative_speed == "ego_minus_ahead"
    assert seen["traffic-aware"][0, 8] == -10
    assert body["window"][0][8] == 10
    np.testing.assert_array_equal(seen["driver-only"], seen["traffic-aware"][:, :6])


def test_auto_discovery_loads_only_complete_hashed_monza_runs(tmp_path, monkeypatch):
    import hashlib
    import json
    import src.monza.simulate as simulate
    from types import SimpleNamespace

    monkeypatch.setattr(simulate, "ROOT", tmp_path)
    run = "fixture-run"
    directory = tmp_path / "checkpoints" / "monza" / run
    directory.mkdir(parents=True)
    records = tmp_path / "results" / "monza" / run
    records.mkdir(parents=True)
    models = {}
    for variant in ("driver-only", "traffic-aware"):
        path = directory / f"{variant}.pt"
        path.write_bytes(b"fixture")
        models[variant] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    record = {"training_complete": True, "circuit": "Monza", "data": "recorded", "seed": 0,
              "relative_speed_definition": "ahead_minus_ego", "models": models}
    (records / "run.json").write_text(json.dumps(record))
    monkeypatch.setattr(simulate, "_load_forecaster", lambda path: SimpleNamespace(
        synthetic=False, circuit="Monza", variant=path.stem))
    predictor = Predictor()
    assert predictor.run == run
    assert predictor.status()["trained"]
    assert predictor.relative_speed == "ahead_minus_ego"
    (directory / "traffic-aware.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash changed"):
        Predictor()
    record["training_complete"] = False
    (records / "run.json").write_text(json.dumps(record))
    assert not Predictor().status()["trained"]


def test_half_a_checkpoint_pair_is_not_silently_replaced_with_formulas(tmp_path):
    (tmp_path / "monza_driver-only_seed0.pt").write_bytes(b"fixture")
    with pytest.raises(FileNotFoundError, match="traffic-aware"):
        Predictor(checkpoint_dir=tmp_path)


def test_actual_checkpoint_serialization_and_inference_round_trip(tmp_path):
    """Random test-only weights exercise loading; they are not trained race weights."""
    pytest.importorskip("torch")
    import numpy as np
    from src.f1_forecasting.model import (Forecaster, ChannelScaler, SpeedScaler,
        MODEL_DEFINITION_VERSION, build_speed_lstm, channels_for_variant, save_checkpoint)

    originals = {}
    for variant in ("driver-only", "traffic-aware"):
        channels = channels_for_variant(variant)
        model = Forecaster(model=build_speed_lstm(variant, seed=0),
            input_scaler=ChannelScaler(np.zeros(len(channels)), np.ones(len(channels)), 1),
            target_scaler=SpeedScaler(180., 10., 1), feature_order=channels, variant=variant,
            model_definition_version=MODEL_DEFINITION_VERSION, synthetic=False, circuit="Monza", data="recorded")
        originals[variant] = model
        save_checkpoint(tmp_path / f"monza_{variant}_seed0.pt", model,
                        {"data": "recorded", "test_fixture": "random weights, not trained"})
    predictor = Predictor(checkpoint_dir=tmp_path)
    body = payload()
    body["window"][0][8] = 10
    result = predictor.predict(body)
    features = np.array(body["window"], dtype=float)
    features[:, 8] *= -1
    np.testing.assert_allclose(result["driver"], originals["driver-only"].predict(features[:, :6]))
    np.testing.assert_allclose(result["traffic"], originals["traffic-aware"].predict(features))
