"""Forecast baselines that share the network's windows and horizons.

History columns are chronological. The last column is the prediction cutoff.
"""

from __future__ import annotations

import numpy as np


def persistence_forecast(last_value: np.ndarray, n_steps: int) -> np.ndarray:
    """Repeat the latest observed continuous value at every future step.

    ``last_value`` has shape ``(n_examples,)``. The result has shape
    ``(n_examples, n_steps)``.
    """

    last = np.asarray(last_value, dtype=np.float64)
    if last.ndim != 1:
        raise ValueError("last_value must have shape (n_examples,)")
    if last.shape[0] == 0:
        raise ValueError("last_value must contain at least one example")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    _require_finite("last_value", last)
    return np.repeat(last[:, None], n_steps, axis=1)


def linear_extrapolation_forecast(
    history: np.ndarray,
    n_steps: int,
    sample_rate_hz: float = 4.0,
    lookback_seconds: float = 1.0,
) -> np.ndarray:
    """Extend a least-squares slope fitted on the previous second.

    ``history`` has shape ``(n_examples, timesteps)``, oldest sample first.
    Times are seconds relative to the last sample. The fit includes the
    sample one second before the cutoff and ignores anything older. With
    fewer than two samples in that window, the forecast falls back to
    persistence.
    """

    series = np.asarray(history, dtype=np.float64)
    if series.ndim != 2 or series.shape[1] < 1:
        raise ValueError("history must have shape (n_examples, timesteps)")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be positive")
    if lookback_seconds <= 0:
        raise ValueError("lookback_seconds must be positive")
    _require_finite("history", series)

    n_examples, n_times = series.shape
    times = (np.arange(n_times) - (n_times - 1)) / sample_rate_hz
    fitted = times >= (-lookback_seconds - 1e-9)
    fit_times = times[fitted]
    if fit_times.size < 2:
        return persistence_forecast(series[:, -1], n_steps)

    centered = fit_times - fit_times.mean()
    variance = float(np.dot(centered, centered))
    if variance == 0:
        return persistence_forecast(series[:, -1], n_steps)

    observed = series[:, fitted]
    observed_mean = observed.mean(axis=1)
    slope = (observed - observed_mean[:, None]) @ centered / variance
    intercept = observed_mean - slope * fit_times.mean()
    future_times = (np.arange(n_steps) + 1) / sample_rate_hz
    return intercept[:, None] + slope[:, None] * future_times[None, :]


def speed_baselines(
    speed_history: np.ndarray,
    n_steps: int,
    sample_rate_hz: float = 4.0,
    lookback_seconds: float = 1.0,
) -> dict[str, np.ndarray]:
    """Persistence and linear-extrapolation speed forecasts for a batch of windows.

    ``speed_history`` has shape ``(n_examples, timesteps)``, cutoff last.
    Returns ``{"persistence": ..., "linear": ...}``, each ``(n_examples, n_steps)``.
    """

    history = np.asarray(speed_history, dtype=np.float64)
    if history.ndim != 2:
        raise ValueError("speed_history must have shape (n_examples, timesteps)")
    return {
        "persistence": persistence_forecast(history[:, -1], n_steps),
        "linear": linear_extrapolation_forecast(
            history, n_steps, sample_rate_hz=sample_rate_hz, lookback_seconds=lookback_seconds
        ),
    }


def state_persistence_forecast(last_state: np.ndarray, n_steps: int) -> np.ndarray:
    """Repeat the latest observed brake state or gear at every future step.

    ``last_state`` is the cutoff state, shape ``(n_examples,)``, or a history
    of shape ``(n_examples, timesteps)`` in chronological order. The last
    column is the cutoff. Earlier columns do not change the forecast.
    """

    states = np.asarray(last_state)
    if states.ndim == 2:
        if states.shape[0] == 0 or states.shape[1] < 1:
            raise ValueError("last_state history must include the cutoff column")
        states = states[:, -1]
    if states.ndim != 1 or states.shape[0] == 0:
        raise ValueError("last_state must have shape (n_examples,) or (n_examples, timesteps)")
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    _require_finite("last_state", np.asarray(states, dtype=np.float64))
    return np.repeat(states[:, None], n_steps, axis=1)


def _require_finite(name: str, values: np.ndarray) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinite values")
