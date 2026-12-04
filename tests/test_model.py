"""Stage A LSTM shape, initialization, scaler, and checkpoint checks.

The training example is a synthetic ramp. These tests do not claim that
the network beat persistence, and they do not use a race session.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from src.f1_forecasting.model import (
    DRIVER_ONLY_CHANNELS,
    FORECAST_STEPS,
    HIDDEN_SIZE,
    INPUT_STEPS,
    MODEL_DEFINITION_VERSION,
    TRAFFIC_AWARE_CHANNELS,
    TRAFFIC_EXTRA_CHANNELS,
    SpeedScaler,
    ChannelScaler,
    build_speed_lstm,
    count_parameters,
    load_forecaster,
    parameter_count_report,
)
from src.f1_forecasting.train import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_PATIENCE,
    make_synthetic_ramp,
    train_speed_model,
)


def _same_weights(left, right) -> bool:
    left_state = left.state_dict()
    right_state = right.state_dict()
    if left_state.keys() != right_state.keys():
        return False
    return all(torch.equal(left_state[key], right_state[key]) for key in left_state)


def test_forward_pass_outputs_eight_speeds():
    driver = build_speed_lstm("driver-only", seed=0)
    traffic = build_speed_lstm("traffic-aware", seed=0)
    driver_out = driver(torch.zeros(4, INPUT_STEPS, len(DRIVER_ONLY_CHANNELS)))
    traffic_out = traffic(torch.zeros(3, INPUT_STEPS, len(TRAFFIC_AWARE_CHANNELS)))
    assert driver_out.shape == (4, FORECAST_STEPS)
    assert traffic_out.shape == (3, FORECAST_STEPS)
    assert driver.lstm.num_layers == 2
    assert driver.lstm.hidden_size == HIDDEN_SIZE
    assert driver.lstm.dropout == 0.1
    assert traffic.lstm.input_size == len(TRAFFIC_AWARE_CHANNELS)
    assert TRAFFIC_AWARE_CHANNELS[: len(DRIVER_ONLY_CHANNELS)] == DRIVER_ONLY_CHANNELS
    assert len(TRAFFIC_EXTRA_CHANNELS) == 8
    with pytest.raises(ValueError, match="not dropped"):
        traffic(torch.zeros(3, INPUT_STEPS, len(DRIVER_ONLY_CHANNELS)))


def test_parameter_counts_differ_and_match_under_a_fixed_seed():
    driver_a = build_speed_lstm("driver-only", seed=0)
    driver_b = build_speed_lstm("driver-only", seed=0)
    traffic_a = build_speed_lstm("traffic-aware", seed=1)
    traffic_b = build_speed_lstm("traffic-aware", seed=1)
    driver_other = build_speed_lstm("driver-only", seed=2)
    report = parameter_count_report(seed=0)
    assert count_parameters(driver_a) == report["driver_only"]
    assert count_parameters(traffic_a) == report["traffic_aware"]
    assert report["difference"] == 4 * HIDDEN_SIZE * len(TRAFFIC_EXTRA_CHANNELS)
    assert count_parameters(driver_a) != count_parameters(traffic_a)
    assert _same_weights(driver_a, driver_b)
    assert _same_weights(traffic_a, traffic_b)
    assert not _same_weights(driver_a, driver_other)


def test_scaler_uses_training_rows_only(tmp_path: Path):
    ramp = make_synthetic_ramp(n_train=16, n_val=1, variant="driver-only", seed=0)
    val_inputs = ramp.train_inputs[:1] + 10_000.0
    val_targets = ramp.train_targets[:1] + 10_000.0
    expected_input = ChannelScaler.fit(ramp.train_inputs)
    expected_target = SpeedScaler.fit(ramp.train_targets)
    leaked_input = ChannelScaler.fit(np.concatenate([ramp.train_inputs, val_inputs], axis=0))
    leaked_target = SpeedScaler.fit(np.concatenate([ramp.train_targets, val_targets], axis=0))
    assert abs(expected_target.mean - leaked_target.mean) > 1.0
    assert not np.allclose(expected_input.mean, leaked_input.mean)

    result = train_speed_model(
        ramp.train_inputs,
        ramp.train_targets,
        val_inputs,
        val_targets,
        variant="driver-only",
        seed=0,
        max_epochs=1,
        batch_size=8,
        checkpoint_path=tmp_path / "scaler.pt",
        circuit="synthetic",
        synthetic=True,
        smoke=False,
    )
    loaded = load_forecaster(result.checkpoint_path)
    assert loaded.target_scaler.n_rows == ramp.train_targets.shape[0]
    assert loaded.input_scaler.n_rows == ramp.train_inputs.shape[0]
    assert loaded.target_scaler.mean == pytest.approx(expected_target.mean, abs=1e-10)
    assert loaded.target_scaler.scale == pytest.approx(expected_target.scale, abs=1e-10)
    assert loaded.input_scaler.mean == pytest.approx(expected_input.mean, abs=1e-10)
    assert loaded.input_scaler.scale == pytest.approx(expected_input.scale, abs=1e-10)
    assert abs(loaded.target_scaler.mean - leaked_target.mean) > 1.0
    assert loaded.synthetic
    assert loaded.data == "synthetic"
    assert loaded.feature_order == DRIVER_ONLY_CHANNELS
    assert loaded.model_definition_version == MODEL_DEFINITION_VERSION


def test_checkpoint_round_trip_matches_predict(tmp_path: Path):
    ramp = make_synthetic_ramp(n_train=16, n_val=4, variant="driver-only", seed=0)
    result = train_speed_model(
        ramp.train_inputs,
        ramp.train_targets,
        ramp.val_inputs,
        ramp.val_targets,
        variant="driver-only",
        seed=0,
        max_epochs=1,
        batch_size=8,
        checkpoint_path=tmp_path / "roundtrip.pt",
        circuit="synthetic",
        synthetic=True,
        smoke=False,
    )
    loaded = load_forecaster(result.checkpoint_path)
    window = ramp.train_inputs[0]
    original = result.forecaster.predict(window)
    restored = loaded.predict(window)
    assert original.shape == (FORECAST_STEPS,)
    assert restored.shape == (FORECAST_STEPS,)
    np.testing.assert_allclose(restored, original, atol=1e-5, rtol=0)
    assert loaded.target_scaler.units == "km/h"
    assert np.isfinite(restored).all()


def test_synthetic_ramp_train_loss_is_finite_and_checkpoint_loads(tmp_path: Path):
    ramp = make_synthetic_ramp(n_train=32, n_val=8, variant="driver-only", seed=0)
    assert ramp.data == "synthetic"
    result = train_speed_model(
        ramp.train_inputs,
        ramp.train_targets,
        ramp.val_inputs,
        ramp.val_targets,
        variant="driver-only",
        seed=0,
        checkpoint_path=tmp_path / "smoke_synthetic_tiny.pt",
        circuit="synthetic",
        synthetic=True,
        smoke=True,
    )
    assert result.config["max_epochs"] == DEFAULT_MAX_EPOCHS == 50
    assert result.config["learning_rate"] == DEFAULT_LEARNING_RATE == 0.001
    assert result.config["batch_size"] == DEFAULT_BATCH_SIZE == 128
    assert result.config["patience"] == DEFAULT_PATIENCE == 5
    assert result.config["smoke"] is True
    assert result.config["data"] == "synthetic"
    assert result.config["circuit"] == "synthetic"
    assert result.epochs_completed == 2
    assert np.isfinite(result.train_mse_initial)
    assert np.isfinite(result.train_mse_final)
    loaded = load_forecaster(result.checkpoint_path)
    forecast = loaded.predict(ramp.train_inputs[0])
    assert forecast.shape == (8,)
    assert np.isfinite(forecast).all()
    sidecar = result.checkpoint_path.with_suffix(".json")
    assert sidecar.is_file()
    assert "synthetic" in sidecar.read_text(encoding="utf-8")
