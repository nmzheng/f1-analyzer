"""Train paired Monza models using the existing shared LSTM trainer."""

from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

from src.f1_forecasting.model import DRIVER_ONLY, TRAFFIC_AWARE, load_forecaster
from src.f1_forecasting.train import train_speed_model
from src.f1_forecasting.windows import ForecastWindows, build_windows
from src.monza.prepare import (CHECKPOINTS, DATA, RESULTS, ROOT, SPLITS, VERSION,
                               file_hash, write_json)


def read_partition(split: str) -> tuple[pd.DataFrame, dict]:
    """Require audited recorded data, with entire weekends assigned before windows."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Unknown split {split!r}")
    frames, hashes = [], {}
    for year, assigned in SPLITS.items():
        if assigned != split:
            continue
        path = DATA / f"{year}.csv"
        audit = json.loads((RESULTS / f"audit_{year}.json").read_text())
        digest = file_hash(path)
        if (audit.get("status") != "ok" or audit.get("source") != "FastF1"
                or audit.get("preparation_version") != VERSION
                or audit.get("data_sha256") != digest):
            raise ValueError(f"{year}: missing, incompatible or changed preparation audit")
        frame = pd.read_csv(path, dtype={"driver": str, "ahead_id": str}, keep_default_na=True)
        if frame.empty or not (frame.split.eq(split).all()
                               and frame.weekend.eq(f"{year}_monza").all()
                               and frame.session.eq("R").all()):
            raise ValueError(f"{year}: invalid Monza weekend/split/session identifiers")
        frames.append(frame)
        hashes[str(year)] = digest
    return pd.concat(frames, ignore_index=True), hashes


def paired_windows(frame: pd.DataFrame) -> tuple[ForecastWindows, ForecastWindows]:
    """Filter once using traffic rules; remove only channels for driver-only."""
    traffic = build_windows(frame)
    if len(traffic.channels) != 14:
        raise ValueError("Monza paired training requires all eight traffic channels")
    if not len(traffic.inputs):
        raise ValueError("No usable Monza windows; inspect the preparation audit")
    driver = ForecastWindows(traffic.inputs[:, :, :6].copy(), traffic.targets.copy(),
                             traffic.example_ids, traffic.channels[:6], traffic.rejections.copy())
    return driver, traffic


def git_record() -> dict:
    def run(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty": bool(run("status", "--porcelain"))}


def environment_record() -> dict:
    import torch
    packages = {}
    for name in ("torch", "numpy", "pandas", "fastf1"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None  # FastF1 is only required during preparation.
    paths = ("src/monza/prepare.py", "src/monza/train.py",
             "src/f1_forecasting/windows.py", "src/f1_forecasting/model.py",
             "src/f1_forecasting/train.py")
    return {"python": sys.version, "packages": packages,
            "device": "cpu", "torch_num_threads": torch.get_num_threads(),
            "source_sha256": {path: file_hash(ROOT / path) for path in paths}}


def window_record(windows: ForecastWindows) -> dict:
    return {"examples": len(windows.inputs), "rejections": windows.rejections,
            "weekends": sorted({entry.weekend for entry in windows.example_ids})}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="New Monza run folder name")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=50)
    args = parser.parse_args(argv)
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("--run must be a single folder name")
    if args.max_epochs < 1 or args.max_epochs > 50:
        parser.error("--max-epochs must be between 1 and the shared cap of 50")
    checkpoint_dir, result_dir = CHECKPOINTS / args.run, RESULTS / args.run
    if checkpoint_dir.exists() or result_dir.exists():
        parser.error("Run already exists; choose a new --run name")
    # Never load test telemetry during fitting or checkpoint selection.
    train_frame, train_hashes = read_partition("train")
    val_frame, val_hashes = read_partition("val")
    train = paired_windows(train_frame)
    val = paired_windows(val_frame)
    persistence_error = val[1].targets - val[1].inputs[:, -1, 0, None]
    record = {"circuit": "Monza", "data": "recorded", "preparation_version": VERSION,
              "relative_speed_definition": "ahead_minus_ego",
              "seed": args.seed, "max_epochs": args.max_epochs,
              "data_sha256": {**train_hashes, **val_hashes},
              "train": window_record(train[1]), "val": window_record(val[1]),
              "validation_persistence_mae_kmh": float(np.abs(persistence_error).mean()),
              "validation_persistence_mae_at_2s_kmh": float(np.abs(persistence_error[:, -1]).mean()),
              "train_valid_traffic_fraction": float(train[1].inputs[:, :, -1].mean()),
              "val_valid_traffic_fraction": float(val[1].inputs[:, :, -1].mean()),
              "training_complete": False, **git_record(), **environment_record(), "models": {}}
    # Mark incomplete runs before fitting, so partial results cannot be evaluated.
    write_json(result_dir / "run.json", record)
    print(f"Monza paired windows: train={len(train[1].inputs)}, validation={len(val[1].inputs)}", flush=True)
    print(f"Validation persistence MAE: {record['validation_persistence_mae_kmh']:.3f} km/h", flush=True)
    for variant, training, validation in zip((DRIVER_ONLY, TRAFFIC_AWARE), train, val):
        print(f"Training Monza {variant} from scratch", flush=True)
        checkpoint = checkpoint_dir / f"{variant}.pt"
        result = train_speed_model(
            training.inputs, training.targets, validation.inputs, validation.targets,
            variant=variant, seed=args.seed, max_epochs=args.max_epochs,
            checkpoint_path=checkpoint, circuit="Monza", synthetic=False,
        )
        reloaded = load_forecaster(checkpoint)
        np.testing.assert_allclose(reloaded.predict(validation.inputs[:2]),
                                   result.forecaster.predict(validation.inputs[:2]),
                                   rtol=1e-6, atol=1e-6)
        record["models"][variant] = {**result.config, "sha256": file_hash(checkpoint)}
        write_json(result_dir / "run.json", record)
    record["training_complete"] = True
    write_json(result_dir / "run.json", record)
    print(f"Saved paired Monza run: {result_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
