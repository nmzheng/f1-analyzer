"""Validation failure analysis for one circuit's specialists.

Loads the validation season only (never the test season), builds the
traffic-aware windows, and scores the saved driver-only and traffic-aware
checkpoints on those same paired windows. The driver-only model sees only
its own leading channels. Nothing is refit or retrained.

Phase comes from the observed speeds over the 2 s forecast horizon,
compared with the last input speed: braking when speed falls at least
10 km/h at any future step (a window that brakes and then accelerates is
braking), accelerating when it only rises at least 10 km/h, otherwise
steady (it stays within 10 km/h throughout). It is an analysis label taken
after the fact; no model receives it.

Writes, under ``results/<circuit>/``:

- ``failure_analysis_seed<seed>.json``: MAE by phase and horizon, by
  driver, and the worst windows
- ``failure_by_phase_seed<seed>.png``: error against forecast horizon,
  one panel per phase, models and both baselines
- ``failure_by_driver_seed<seed>.png``: MAE per driver, both models
- ``failure_examples_seed<seed>.png``: the 3 worst windows of each model
  (each from a different driver, no window shown twice), as historical
  replay. Picking only one model's failures would flatter the other model.

    .venv/bin/python -m src.f1_forecasting.failure_analysis --circuit Bahrain --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.f1_forecasting.baselines import (  # noqa: E402
    linear_extrapolation_forecast,
    persistence_forecast,
)
from src.f1_forecasting.evaluate import (  # noqa: E402
    CANONICAL_CIRCUITS,
    POINT_HORIZONS_S,
    _horizon_index,
)
from src.f1_forecasting.laps import load_race_lap_table, training_seasons  # noqa: E402
from src.f1_forecasting.model import (  # noqa: E402
    DRIVER_ONLY,
    FORECAST_STEPS,
    SAMPLE_RATE_HZ,
    TRAFFIC_AWARE,
    channels_for_variant,
    load_forecaster,
)
from src.f1_forecasting.train import driver_only_inputs  # noqa: E402
from src.f1_forecasting.windows import build_windows  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PHASE_THRESHOLD_KMH = 10.0
PHASES = ("braking", "steady", "accelerating")
N_EXAMPLES_PER_MODEL = 3
COLORS = {
    DRIVER_ONLY: "#257de0",
    TRAFFIC_AWARE: "#f47230",
    "persistence": "#666666",
    "linear": "#666666",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def phase_labels(last_input_speed: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Braking, steady or accelerating from the extremes over the horizon.

    Any future drop of at least the threshold is braking, even if speed
    recovers before the horizon ends. Otherwise any rise of at least the
    threshold is accelerating. Everything else stays within the threshold.
    """

    change = np.asarray(targets, dtype=np.float64) - np.asarray(last_input_speed, dtype=np.float64)[:, None]
    labels = np.full(change.shape[0], "steady", dtype=object)
    labels[change.max(axis=1) >= PHASE_THRESHOLD_KMH] = "accelerating"
    labels[change.min(axis=1) <= -PHASE_THRESHOLD_KMH] = "braking"
    return labels


def _predict(forecaster, inputs: np.ndarray, batch_size: int = 2048) -> np.ndarray:
    return np.concatenate(
        [forecaster.predict(inputs[i:i + batch_size]) for i in range(0, len(inputs), batch_size)]
    ).reshape(len(inputs), FORECAST_STEPS)


def _mae_row(error: np.ndarray) -> dict:
    row = {"all": float(error.mean())}
    for seconds in POINT_HORIZONS_S:
        row[f"{seconds:g}s"] = float(error[:, _horizon_index(seconds, FORECAST_STEPS, SAMPLE_RATE_HZ)].mean())
    return row


def _style(ax) -> None:
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def _series_style(name: str) -> dict:
    return {
        "color": COLORS[name],
        "lw": 2 if name in (DRIVER_ONLY, TRAFFIC_AWARE) else 1.5,
        "ls": "--" if name == "linear" else "-",
        "label": name,
    }


def analyse(circuit: str, seed: int) -> dict:
    _train_years, val_years = training_seasons()
    folder = ROOT / "results" / circuit.lower()
    checkpoints = {
        variant: ROOT / "checkpoints" / f"{circuit.lower()}_{variant}_seed{seed}.pt"
        for variant in (DRIVER_ONLY, TRAFFIC_AWARE)
    }
    for path in checkpoints.values():
        if not path.is_file():
            raise FileNotFoundError(f"missing checkpoint {path}")
    frames = [load_race_lap_table(circuit, season, traffic=True)[0] for season in val_years]
    built = build_windows(pd.concat(frames, ignore_index=True))
    if built.channels != channels_for_variant(TRAFFIC_AWARE):
        raise RuntimeError("window channels do not match the traffic-aware model")
    inputs, actual = built.inputs, np.asarray(built.targets, dtype=np.float64)
    history = np.asarray(inputs[:, :, 0], dtype=np.float64)
    forecasts = {
        DRIVER_ONLY: _predict(load_forecaster(checkpoints[DRIVER_ONLY]), driver_only_inputs(inputs, built.channels)),
        TRAFFIC_AWARE: _predict(load_forecaster(checkpoints[TRAFFIC_AWARE]), inputs),
        "persistence": persistence_forecast(history[:, -1], FORECAST_STEPS),
        "linear": linear_extrapolation_forecast(
            history, FORECAST_STEPS, sample_rate_hz=SAMPLE_RATE_HZ, lookback_seconds=1.0
        ),
    }
    errors = {name: np.abs(forecast - actual) for name, forecast in forecasts.items()}
    phases = phase_labels(history[:, -1], actual)
    drivers = np.array([example.driver for example in built.example_ids])

    by_phase = {}
    for phase in PHASES:
        mask = phases == phase
        by_phase[phase] = {
            "n_windows": int(mask.sum()),
            "share": float(mask.mean()),
            **{name: _mae_row(error[mask]) for name, error in errors.items()},
            "per_step": {name: error[mask].mean(axis=0).tolist() for name, error in errors.items()},
        }
    by_driver = {}
    for driver in sorted(set(drivers)):
        mask = drivers == driver
        by_driver[driver] = {"n_windows": int(mask.sum())}
        by_driver[driver].update({name: float(error[mask].mean()) for name, error in errors.items()})

    worst: list[tuple[str, int]] = []
    shown: set[int] = set()
    for variant in (DRIVER_ONLY, TRAFFIC_AWARE):
        seen_drivers: set[str] = set()
        for index in np.argsort(errors[variant].mean(axis=1))[::-1]:
            driver = built.example_ids[index].driver
            if driver in seen_drivers or int(index) in shown:
                continue
            seen_drivers.add(driver)
            shown.add(int(index))
            worst.append((variant, int(index)))
            if len(seen_drivers) == N_EXAMPLES_PER_MODEL:
                break
    examples = []
    for selected_by, index in worst:
        example = built.example_ids[index]
        examples.append({
            "selected_as_worst_for": selected_by,
            "weekend": example.weekend,
            "driver": example.driver,
            "lap": int(example.lap),
            "cutoff_time_s": float(example.cutoff_time),
            "phase": str(phases[index]),
            "brake_at_cutoff": bool(inputs[index, -1, built.channels.index("brake")] > 0.5),
            "ahead_valid_at_cutoff": bool(inputs[index, -1, -1] > 0.5),
            **{f"{name}_mae_kmh": float(error[index].mean()) for name, error in errors.items()},
            "history_kmh": history[index].tolist(),
            "actual_kmh": actual[index].tolist(),
            **{f"{name}_kmh": forecasts[name][index].tolist() for name in forecasts},
        })

    report = {
        "circuit": circuit,
        "seed": seed,
        "split": "validation",
        "seasons": list(val_years),
        "test_seasons_loaded": False,
        "windows": "traffic-aware windows (paired); the driver-only model is scored on their leading driver-only channels",
        "n_windows": int(len(actual)),
        "checkpoints": {k: str(v.relative_to(ROOT)) for k, v in checkpoints.items()},
        "phase_definition": (
            f"observed future speeds against the last input speed: any step "
            f"<= -{PHASE_THRESHOLD_KMH:g} km/h is braking (even if speed recovers), "
            f"else any step >= +{PHASE_THRESHOLD_KMH:g} km/h is accelerating, else steady. "
            "Not a model input."
        ),
        "overall": {name: _mae_row(error) for name, error in errors.items()},
        "by_phase": by_phase,
        "by_driver": by_driver,
        "worst_windows": examples,
        "track_temperature": "not analysed: one validation weekend gives almost no temperature spread",
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"failure_analysis_seed{seed}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def plot_phase(report: dict, out: Path) -> None:
    steps = (np.arange(FORECAST_STEPS) + 1) / SAMPLE_RATE_HZ
    fig, axes = plt.subplots(1, len(PHASES), figsize=(12, 4), sharey=True, constrained_layout=True)
    for ax, phase in zip(axes, PHASES):
        block = report["by_phase"][phase]
        for name in (DRIVER_ONLY, TRAFFIC_AWARE, "persistence", "linear"):
            ax.plot(steps, block["per_step"][name], **_series_style(name))
        ax.set_title(f"{phase}: {block['n_windows']:,} windows ({block['share']:.0%})",
                     loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("seconds ahead", color=MUTED)
        _style(ax)
    axes[0].set_ylabel("MAE, km/h", color=MUTED)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        f"{report['circuit']} validation {', '.join(map(str, report['seasons']))}, seed "
        f"{report['seed']}: error by forecast horizon and phase",
        x=0.01, ha="left", color=TEXT, fontsize=12,
    )
    fig.text(0.01, -0.05, "Braking: speed falls 10+ km/h at any point in the 2 s horizon. "
             "Accelerating: only rises 10+ km/h. Steady: stays within 10 km/h. "
             "Paired traffic-aware windows. Historical replay.", fontsize=8, color=MUTED)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_drivers(report: dict, out: Path) -> None:
    rows = sorted(report["by_driver"].items(), key=lambda item: item[1][DRIVER_ONLY])
    names = [driver for driver, _ in rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(names) + 1.4), constrained_layout=True)
    for variant in (DRIVER_ONLY, TRAFFIC_AWARE):
        ax.scatter([row[variant] for _, row in rows], y, s=40, color=COLORS[variant],
                   edgecolor="white", lw=1.5, label=variant, zorder=3)
    ax.set_yticks(y, names)
    ax.set_xlabel("validation MAE, km/h (all 8 steps)", color=MUTED)
    ax.set_title(f"{report['circuit']} validation, seed {report['seed']}: MAE by driver",
                 loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_examples(report: dict, out: Path) -> None:
    examples = report["worst_windows"]
    past = (np.arange(len(examples[0]["history_kmh"])) - len(examples[0]["history_kmh"]) + 1) / SAMPLE_RATE_HZ
    future = (np.arange(FORECAST_STEPS) + 1) / SAMPLE_RATE_HZ
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, constrained_layout=True)
    for ax, ex in zip(axes.flat, examples):
        ax.plot(past, ex["history_kmh"], color=TEXT, lw=1.5, label="observed history")
        ax.plot(future, ex["actual_kmh"], color=TEXT, lw=1.5, ls=":", label="actual future")
        for name in (DRIVER_ONLY, TRAFFIC_AWARE, "persistence"):
            ax.plot(future, ex[f"{name}_kmh"], **_series_style(name))
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(
            f"worst for {ex['selected_as_worst_for']}: {ex['driver']} lap {ex['lap']}, {ex['phase']}\n"
            f"MAE driver-only {ex[f'{DRIVER_ONLY}_mae_kmh']:.0f}, "
            f"traffic-aware {ex[f'{TRAFFIC_AWARE}_mae_kmh']:.0f} km/h",
            loc="left", color=TEXT, fontsize=9,
        )
        _style(ax)
    for ax in axes[-1]:
        ax.set_xlabel("seconds from prediction cutoff", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("speed, km/h", color=MUTED)
    axes.flat[0].legend(frameon=False, fontsize=7, loc="lower left")
    fig.suptitle(
        f"Historical replay: worst {report['circuit']} validation windows, top row driver-only, "
        f"bottom row traffic-aware (one per driver), seed {report['seed']}",
        x=0.01, ha="left", color=TEXT, fontsize=12,
    )
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--circuit", choices=CANONICAL_CIRCUITS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    report = analyse(args.circuit, args.seed)
    folder = ROOT / "results" / args.circuit.lower()
    plot_phase(report, folder / f"failure_by_phase_seed{args.seed}.png")
    plot_drivers(report, folder / f"failure_by_driver_seed{args.seed}.png")
    plot_examples(report, folder / f"failure_examples_seed{args.seed}.png")
    for phase in PHASES:
        block = report["by_phase"][phase]
        print(
            f"{phase}: n={block['n_windows']} "
            + " ".join(f"{name}={block[name]['all']:.2f}" for name in COLORS)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
