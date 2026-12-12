"""Evaluate saved Monza models on the frozen 2025 test weekend."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.f1_forecasting.model import DRIVER_ONLY, TRAFFIC_AWARE, load_forecaster
from src.monza.prepare import CHECKPOINTS, RESULTS, VERSION, file_hash, write_json
from src.monza.train import paired_windows, read_partition, window_record


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    return {"mae_kmh": float(np.mean(np.abs(error))),
            "rmse_kmh": float(np.sqrt(np.mean(error ** 2))),
            "mae_at_2s_kmh": float(np.mean(np.abs(error[:, -1]))),
            "rmse_at_2s_kmh": float(np.sqrt(np.mean(error[:, -1] ** 2))),
            "mae_by_step_kmh": np.mean(np.abs(error), axis=0).tolist()}


def predict_batches(forecaster, inputs: np.ndarray) -> np.ndarray:
    return np.concatenate([forecaster.predict(inputs[start:start + 512])
                           for start in range(0, len(inputs), 512)])


def plot_example(path: Path, windows, predictions: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(np.arange(-39, 1) / 4, windows.inputs[0, :, 0], label="Observed history")
    future = np.arange(1, 9) / 4
    ax.plot(future, windows.targets[0], "k-o", label="Recorded future")
    for name, values in predictions.items():
        ax.plot(future, values[0], "--", label=name)
    ax.axvline(0, color="gray", linewidth=1)
    ax.set(xlabel="Seconds from prediction cutoff", ylabel="Speed (km/h)",
           title=f"Monza test example: {windows.example_ids[0]}")
    ax.legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    if Path(args.run).name != args.run or args.run in {".", ".."}:
        parser.error("--run must be a single folder name")
    directory = RESULTS / args.run
    record = json.loads((directory / "run.json").read_text())
    if not record.get("training_complete") or record.get("preparation_version") != VERSION:
        raise ValueError("Run is incomplete or uses different preparation")
    output = directory / "test"
    if output.exists():
        raise FileExistsError("Test evaluation already exists for this run")
    # A changed train/validation dataset cannot silently accompany a checkpoint.
    for split in ("train", "val"):
        _, hashes = read_partition(split)
        if any(record["data_sha256"].get(year) != digest for year, digest in hashes.items()):
            raise ValueError("Training/validation data changed since training")
    frame, hashes = read_partition("test")
    driver, traffic = paired_windows(frame)
    predictions = {"persistence": np.repeat(driver.inputs[:, -1, 0, None], 8, axis=1)}
    for variant, windows in ((DRIVER_ONLY, driver), (TRAFFIC_AWARE, traffic)):
        path = CHECKPOINTS / args.run / f"{variant}.pt"
        if file_hash(path) != record["models"][variant]["sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        model = load_forecaster(path)
        if model.synthetic or model.circuit != "Monza" or model.variant != variant:
            raise ValueError("Evaluation requires recorded Monza checkpoints of the right variant")
        predictions[variant] = predict_batches(model, windows.inputs)
    report = {"circuit": "Monza", "split": "test", "data": "recorded",
              "data_sha256": hashes, "windows": window_record(traffic),
              "metrics": {name: metrics(driver.targets, values)
                          for name, values in predictions.items()}}
    output.mkdir(parents=True)
    np.savez_compressed(output / "predictions.npz", actual=driver.targets, **predictions)
    pd.DataFrame([asdict(entry) for entry in driver.example_ids]).to_csv(output / "examples.csv", index=False)
    plot_example(output / "example.png", driver, predictions)
    write_json(output / "metrics.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
