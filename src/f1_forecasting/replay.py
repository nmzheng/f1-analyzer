"""Precomputed forecasts for the demo, and the data the demo reads.

The demo never runs a network live. It reads replay files written here.

Replay file (``.npz``, schema ``replay-v2``; ``replay-v1`` files still load)
----------------------------------------------------------------------------
A replay file is a superset of the ``evaluate.save_predictions`` contract,
so ``evaluate.load_predictions`` and ``python -m src.evaluate`` read it
unchanged. One file holds one checkpoint pair (training circuit, seed)
scored on one race of one test circuit. Both variants are scored on the
same windows: the traffic-aware windows when a traffic-aware checkpoint is
given, otherwise the driver-only windows.

Keys shared with ``save_predictions`` (speeds in km/h, 8 steps at 4 Hz):

- ``y_true`` (n, 8), ``y_pred`` (n, 8) driver-only forecast,
  ``y_pred_traffic_aware`` (n, 8) when available, ``speed_history`` (n, 40)
- ``weekend`` (n,), ``session`` (n,)
- ``run_id``, ``training_circuit``, ``test_circuit``, ``seed``,
  ``sample_rate_hz``, ``variant`` (always ``driver-only`` for ``y_pred``)

Replay-only keys:

- ``driver`` (n,), ``lap`` (n,), ``cutoff_time`` (n,) session seconds of
  the last input step
- forecasts and speeds are stored as float32 in a compressed file
  (about 5x smaller than v1). ``persistence`` and ``linear`` are not stored:
  :func:`load_replay` recomputes them from ``speed_history``
- ``split`` (``train``, ``val`` or ``test``) and ``data`` (``recorded`` or
  ``synthetic``)
- ``checkpoint_driver_only``, ``checkpoint_traffic_aware`` (file names)
- ``replay_schema``

This command exports train and validation races only; ``laps.load_race_lap_table``
refuses the test season. Test replays come from ``final_evaluate run``,
after the Stage 4 freeze.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.replay --test-circuit Bahrain --season 2024 \\
        --driver-only checkpoints/monza_driver-only_seed0.pt \\
        --traffic-aware checkpoints/monza_traffic-aware_seed0.pt
    .venv/bin/python -m src.f1_forecasting.replay --fixture

Files go to results/demo/ (``*.npz`` is git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.f1_forecasting.baselines import speed_baselines
from src.f1_forecasting.download import ROOT
from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS, DRIVER_ONLY, TRAFFIC_AWARE
from src.f1_forecasting.model import FORECAST_STEPS, INPUT_STEPS, SAMPLE_RATE_HZ

REPLAY_SCHEMA = "replay-v2"
READABLE_SCHEMAS = ("replay-v1", REPLAY_SCHEMA)
DEMO_DIR = ROOT / "results" / "demo"
SPLIT_NAMES = ("train", "val", "test")
DATA_LABELS = ("recorded", "synthetic")
_PER_WINDOW = ("y_true", "y_pred", "speed_history", "weekend", "session", "driver", "lap", "cutoff_time")
_SCALARS = (
    "run_id",
    "training_circuit",
    "test_circuit",
    "seed",
    "sample_rate_hz",
    "variant",
    "split",
    "data",
    "checkpoint_driver_only",
    "checkpoint_traffic_aware",
    "replay_schema",
)


def save_replay(
    path: Path | str,
    *,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    speed_history: np.ndarray,
    weekend,
    session,
    driver,
    lap,
    cutoff_time,
    run_id: str,
    training_circuit: str,
    test_circuit: str,
    seed: int,
    split: str,
    data: str,
    y_pred_traffic_aware: np.ndarray | None = None,
    checkpoint_driver_only: str = "",
    checkpoint_traffic_aware: str = "",
) -> Path:
    """Validate and write one replay file. Speeds are km/h."""

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    history = np.asarray(speed_history, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        raise ValueError("a replay needs at least one window")
    if y_true.shape != (n, FORECAST_STEPS) or y_pred.shape != (n, FORECAST_STEPS):
        raise ValueError(f"y_true and y_pred must have shape (n, {FORECAST_STEPS})")
    if history.shape != (n, INPUT_STEPS):
        raise ValueError(f"speed_history must have shape (n, {INPUT_STEPS})")
    if training_circuit not in CANONICAL_CIRCUITS or test_circuit not in CANONICAL_CIRCUITS:
        raise ValueError(f"circuits must be among {CANONICAL_CIRCUITS}")
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}")
    if data not in DATA_LABELS:
        raise ValueError(f"data must be one of {DATA_LABELS}")
    ids = {name: np.asarray(list(values)) for name, values in
           (("weekend", weekend), ("session", session), ("driver", driver))}
    lap = np.asarray(lap, dtype=np.int64)
    cutoff_time = np.asarray(cutoff_time, dtype=np.float64)
    for name, values in (*ids.items(), ("lap", lap), ("cutoff_time", cutoff_time)):
        if values.shape != (n,):
            raise ValueError(f"{name} must have one entry per window")
    for name, values in (("y_true", y_true), ("y_pred", y_pred), ("speed_history", history)):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains NaN or infinite values")
    payload = {
        "y_true": y_true.astype(np.float32),
        "y_pred": y_pred.astype(np.float32),
        "speed_history": history.astype(np.float32),
        **ids,
        "lap": lap,
        "cutoff_time": cutoff_time,
        "run_id": np.asarray(str(run_id)),
        "training_circuit": np.asarray(training_circuit),
        "test_circuit": np.asarray(test_circuit),
        "seed": np.int64(seed),
        "sample_rate_hz": np.float64(SAMPLE_RATE_HZ),
        "variant": np.asarray(DRIVER_ONLY),
        "split": np.asarray(split),
        "data": np.asarray(data),
        "checkpoint_driver_only": np.asarray(checkpoint_driver_only),
        "checkpoint_traffic_aware": np.asarray(checkpoint_traffic_aware),
        "replay_schema": np.asarray(REPLAY_SCHEMA),
    }
    if y_pred_traffic_aware is not None:
        traffic = np.asarray(y_pred_traffic_aware, dtype=np.float64)
        if traffic.shape != (n, FORECAST_STEPS) or not np.isfinite(traffic).all():
            raise ValueError("y_pred_traffic_aware must be finite with the shape of y_pred")
        payload["y_pred_traffic_aware"] = traffic.astype(np.float32)
    destination = Path(path)
    if destination.suffix != ".npz":
        destination = destination.with_suffix(".npz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **payload)
    return destination


def load_replay(path: Path | str) -> dict:
    """Read a replay file. Scalars come back as Python values."""

    with np.load(path, allow_pickle=False) as stored:
        if "replay_schema" not in stored.files or str(stored["replay_schema"].item()) not in READABLE_SCHEMAS:
            raise ValueError(f"{path} is not a replay file ({', '.join(READABLE_SCHEMAS)})")
        out = {name: stored[name] for name in _PER_WINDOW}
        for name in ("y_true", "y_pred", "speed_history"):
            out[name] = out[name].astype(np.float64)
        for name in ("weekend", "session", "driver"):
            out[name] = out[name].astype(str)
        if "y_pred_traffic_aware" in stored.files:
            out["y_pred_traffic_aware"] = stored["y_pred_traffic_aware"].astype(np.float64)
        for name in _SCALARS:
            out[name] = stored[name].item()
        out["seed"] = int(out["seed"])
        out["sample_rate_hz"] = float(out["sample_rate_hz"])
    out.update(speed_baselines(out["speed_history"], FORECAST_STEPS, sample_rate_hz=SAMPLE_RATE_HZ))
    out["path"] = str(path)
    out["weekends"] = sorted(set(out["weekend"].tolist()))
    out["n_windows"] = len(out["y_true"])
    out["has_traffic_aware"] = "y_pred_traffic_aware" in out
    return out


def describe_replay(replay: dict) -> str:
    """One-line label for a replay or a ``replay_catalog`` entry."""

    models = "driver-only + traffic-aware" if replay["has_traffic_aware"] else "driver-only"
    return (
        f"{replay['training_circuit']} model (seed {replay['seed']}, {models}) on "
        f"{', '.join(replay['weekends'])} {replay['split']} ({replay['data']}), {replay['n_windows']} windows"
    )


def replay_catalog(directory: Path | str = DEMO_DIR) -> list[dict]:
    """What each replay file in ``directory`` holds, without loading its forecasts.

    Sorted by file name. Other npz files are skipped.
    """

    found = []
    for path in sorted(Path(directory).glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as stored:
                if "replay_schema" not in stored.files or str(stored["replay_schema"].item()) not in READABLE_SCHEMAS:
                    continue
                entry = {name: stored[name].item() for name in ("training_circuit", "test_circuit", "split", "data")}
                weekends = stored["weekend"].astype(str)
                entry.update(
                    path=str(path),
                    seed=int(stored["seed"].item()),
                    weekends=sorted(set(weekends.tolist())),
                    n_windows=len(weekends),
                    has_traffic_aware="y_pred_traffic_aware" in stored.files,
                )
        except (OSError, ValueError):
            continue
        found.append(entry)
    return found


def lap_windows(replay: dict, *, weekend: str, driver: str, lap: int) -> np.ndarray:
    """Positions of one lap's windows in cutoff order."""

    picked = np.flatnonzero((replay["weekend"] == weekend) & (replay["driver"] == driver) & (replay["lap"] == lap))
    return picked[np.argsort(replay["cutoff_time"][picked], kind="stable")]


def window_errors(replay: dict, position: int) -> dict[str, float]:
    """Full-forecast MAE of each forecast for one window, in km/h."""

    truth = replay["y_true"][position]
    forecasts = {"driver-only": replay["y_pred"][position], "persistence": replay["persistence"][position], "linear": replay["linear"][position]}
    if "y_pred_traffic_aware" in replay:
        forecasts["traffic-aware"] = replay["y_pred_traffic_aware"][position]
    return {name: float(np.mean(np.abs(values - truth))) for name, values in forecasts.items()}


# ---------------------------------------------------------------- matrices

MATRIX_KINDS = {
    "driver-only": ("error_matrix_long.csv", DRIVER_ONLY, "mae"),
    "traffic-aware": ("error_matrix_long.csv", TRAFFIC_AWARE, "mae"),
    "improvement (driver-only minus traffic-aware)": ("error_matrix_improvement_long.csv", None, "improvement_mae"),
}


def load_matrix_rows(results_dir: Path | str = ROOT / "results") -> dict[str, pd.DataFrame]:
    """All long-form matrix rows under ``results_dir``, tagged with their file."""

    out = {}
    for name in ("error_matrix_long.csv", "error_matrix_improvement_long.csv"):
        frames = []
        for path in sorted(Path(results_dir).rglob(name)):
            frame = pd.read_csv(path)
            frame["source_file"] = str(path.relative_to(results_dir))
            frames.append(frame)
        out[name] = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out


def matrix_table(rows: dict[str, pd.DataFrame], kind: str, *, horizon: str = "full", seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A 4 by 4 table (rows: training circuit, columns: test circuit) and its source rows.

    Raises ValueError when two files give the same cell, so a stale copy
    cannot silently win.
    """

    file_name, variant, value = MATRIX_KINDS[kind]
    frame = rows.get(file_name, pd.DataFrame())
    empty = pd.DataFrame(np.nan, index=list(CANONICAL_CIRCUITS), columns=list(CANONICAL_CIRCUITS))
    empty.index.name = "training circuit"
    if frame.empty:
        return empty, frame
    picked = frame[(frame["horizon"].astype(str) == horizon) & (frame["seed"] == seed)]
    if variant is not None:
        picked = picked[picked["variant"] == variant]
    duplicated = picked.duplicated(["training_circuit", "test_circuit"], keep=False)
    if duplicated.any():
        clash = picked[duplicated][["training_circuit", "test_circuit", "source_file"]]
        raise ValueError(f"more than one value for these cells:\n{clash.to_string(index=False)}")
    table = empty.copy()
    for row in picked.itertuples(index=False):
        table.loc[row.training_circuit, row.test_circuit] = float(getattr(row, value))
    return table, picked


# ----------------------------------------------------------------- fixture

def synthetic_replay(path: Path | str) -> Path:
    """Write a small labeled synthetic replay for developing the demo.

    Not FastF1 data and not a trained model. Two drivers, two laps each,
    speeds follow a smooth wave so the plots look like a lap.
    """

    rng = np.random.default_rng(0)
    rows = {k: [] for k in ("history", "future", "weekend", "driver", "lap", "cutoff")}
    dt = 1.0 / SAMPLE_RATE_HZ
    for d_i, driver in enumerate(("AAA", "BBB")):
        for lap in (5, 6):
            lap_start = 100.0 * lap + d_i
            t = np.arange(0, 90, dt)
            speed = 200 + 90 * np.sin(2 * np.pi * t / 30 + d_i) + rng.normal(0, 2, t.size)
            for cutoff in range(INPUT_STEPS - 1, t.size - FORECAST_STEPS, int(SAMPLE_RATE_HZ)):
                rows["history"].append(speed[cutoff - INPUT_STEPS + 1 : cutoff + 1])
                rows["future"].append(speed[cutoff + 1 : cutoff + 1 + FORECAST_STEPS])
                rows["weekend"].append("synthetic-weekend")
                rows["driver"].append(driver)
                rows["lap"].append(lap)
                rows["cutoff"].append(lap_start + t[cutoff])
    history = np.array(rows["history"])
    future = np.array(rows["future"])
    slope = (history[:, -1] - history[:, -5])[:, None] * (np.arange(1, FORECAST_STEPS + 1) / 4.0)[None, :]
    return save_replay(
        path,
        y_true=future,
        y_pred=history[:, -1:] + 0.8 * slope,
        y_pred_traffic_aware=history[:, -1:] + 0.9 * slope,
        speed_history=history,
        weekend=rows["weekend"],
        session=["R"] * len(history),
        driver=rows["driver"],
        lap=rows["lap"],
        cutoff_time=rows["cutoff"],
        run_id="synthetic-replay-fixture",
        training_circuit="Bahrain",
        test_circuit="Bahrain",
        seed=0,
        split="val",
        data="synthetic",
    )


# --------------------------------------------------------------------- CLI

def checkpoint_seed(path: Path) -> int:
    """Seed recorded in a checkpoint's run record."""

    import torch

    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(Path(path), map_location="cpu")
    seed = payload.get("record", {}).get("seed")
    if seed is None:
        raise ValueError(f"{path} does not record a seed")
    return int(seed)


def export_race(
    *,
    test_circuit: str,
    season: int,
    driver_only_path: Path,
    traffic_aware_path: Path | None,
    drivers: list[str] | None,
    out_dir: Path,
) -> Path:
    """Score saved checkpoints on one train or validation race and save a replay."""

    from src.f1_forecasting.laps import load_race_lap_table
    from src.f1_forecasting.manifest import SPLITS
    from src.f1_forecasting.model import load_forecaster
    from src.f1_forecasting.train import driver_only_inputs
    from src.f1_forecasting.windows import build_windows

    driver_model = load_forecaster(driver_only_path)
    traffic_model = load_forecaster(traffic_aware_path) if traffic_aware_path else None
    if driver_model.variant != DRIVER_ONLY or driver_model.data != "recorded":
        raise ValueError(f"{driver_only_path} is not a recorded driver-only checkpoint")
    seed = checkpoint_seed(driver_only_path)
    if traffic_model is not None:
        if traffic_model.variant != TRAFFIC_AWARE or traffic_model.data != "recorded":
            raise ValueError(f"{traffic_aware_path} is not a recorded traffic-aware checkpoint")
        if traffic_model.circuit != driver_model.circuit or checkpoint_seed(traffic_aware_path) != seed:
            raise ValueError("the two checkpoints must share a training circuit and a seed")

    table, _ = load_race_lap_table(test_circuit, season, traffic=traffic_model is not None)
    if drivers:
        table = table[table["driver"].isin(drivers)]
        if table.empty:
            raise ValueError(f"none of {drivers} has usable laps in {test_circuit} {season}")
    built = build_windows(table)
    if len(built.targets) == 0:
        raise ValueError("no windows survived the filters")
    if traffic_model is not None:
        y_traffic = traffic_model.predict(built.inputs)
        y_driver = driver_model.predict(driver_only_inputs(built.inputs, built.channels))
    else:
        y_traffic = None
        y_driver = driver_model.predict(built.inputs)
    ids = built.example_ids
    name = f"{driver_model.circuit.lower()}_on_{test_circuit.lower()}_{season}_seed{seed}"
    return save_replay(
        out_dir / f"{name}.npz",
        y_true=built.targets,
        y_pred=y_driver,
        y_pred_traffic_aware=y_traffic,
        speed_history=built.inputs[:, :, 0],
        weekend=[e.weekend for e in ids],
        session=[e.session for e in ids],
        driver=[e.driver for e in ids],
        lap=[e.lap for e in ids],
        cutoff_time=[e.cutoff_time for e in ids],
        run_id=name,
        training_circuit=driver_model.circuit,
        test_circuit=test_circuit,
        seed=seed,
        split=SPLITS[season],
        data="recorded",
        checkpoint_driver_only=Path(driver_only_path).name,
        checkpoint_traffic_aware=Path(traffic_aware_path).name if traffic_aware_path else "",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixture", action="store_true", help="write the labeled synthetic replay and stop")
    parser.add_argument("--test-circuit", choices=CANONICAL_CIRCUITS)
    parser.add_argument("--season", type=int)
    parser.add_argument("--driver-only", type=Path, help="driver-only checkpoint (.pt)")
    parser.add_argument("--traffic-aware", type=Path, default=None, help="traffic-aware checkpoint (.pt), same circuit and seed")
    parser.add_argument("--drivers", nargs="+", default=None, help="three-letter codes; default: every driver")
    parser.add_argument("--out", type=Path, default=DEMO_DIR)
    args = parser.parse_args(argv)

    if args.fixture:
        path = synthetic_replay(args.out / "synthetic_fixture.npz")
        print(f"wrote {path} (synthetic: not FastF1 data, not a trained model)")
        return 0
    if args.test_circuit is None or args.season is None or args.driver_only is None:
        parser.error("--test-circuit, --season and --driver-only are required without --fixture")
    path = export_race(
        test_circuit=args.test_circuit,
        season=args.season,
        driver_only_path=args.driver_only,
        traffic_aware_path=args.traffic_aware,
        drivers=args.drivers,
        out_dir=args.out,
    )
    print(f"wrote {path}: {describe_replay(load_replay(path))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
