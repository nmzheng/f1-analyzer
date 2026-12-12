"""Learning curves for one circuit and seed, from the saved validation records.

Reads ``results/<circuit>/<variant>_seed<seed>_validation.json`` for each
variant that exists and writes ``results/<circuit>/learning_curves_seed<seed>.png``.
Left panel: training MSE on scaled speed. Right panel: in-circuit validation
MAE in km/h, with the persistence and linear baselines on those same
validation windows and a ring on the saved epoch. Nothing is retrained.

    .venv/bin/python -m src.f1_forecasting.plot_learning_curves --circuit Bahrain --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.f1_forecasting.evaluate import CANONICAL_CIRCUITS  # noqa: E402
from src.f1_forecasting.model import DRIVER_ONLY, TRAFFIC_AWARE  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SERIES = {DRIVER_ONLY: "#257de0", TRAFFIC_AWARE: "#f47230"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def load_records(circuit: str, seed: int) -> dict[str, dict]:
    folder = ROOT / "results" / circuit.lower()
    records = {}
    for variant in SERIES:
        path = folder / f"{variant}_seed{seed}_validation.json"
        if path.is_file():
            records[variant] = json.loads(path.read_text(encoding="utf-8"))
    return records


def plot(circuit: str, seed: int, records: dict[str, dict], out: Path) -> Path:
    fig, (ax_mse, ax_mae) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for variant, record in records.items():
        epochs = [row["epoch"] for row in record["epochs"]]
        color = SERIES[variant]
        ax_mse.plot(epochs, [row["train_mse"] for row in record["epochs"]],
                    color=color, lw=2, label=variant)
        ax_mae.plot(epochs, [row["val_mae_kmh"] for row in record["epochs"]],
                    color=color, lw=2, label=variant)
        saved = record["saved_epoch"]
        best = record["best_validation_mae_kmh"]
        ax_mae.scatter([saved], [best], s=70, facecolor="white", edgecolor=color, lw=2, zorder=3)
        ax_mae.annotate(f"saved epoch {saved}: {best:.2f} km/h", (saved, best),
                        textcoords="offset points", xytext=(6, 8), fontsize=8, color=TEXT)

    first = next(iter(records.values()))
    baseline_text = (
        f"validation baselines (same windows): persistence "
        f"{first['validation_persistence_mae_kmh']:.1f} km/h, linear "
        f"{first['validation_linear_mae_kmh']:.1f} km/h. Both sit far above this axis."
    )
    ax_mse.set_title("Training loss", loc="left", color=TEXT, fontsize=11)
    ax_mse.set_ylabel("MSE on scaled speed", color=MUTED)
    ax_mae.set_title("In-circuit validation MAE", loc="left", color=TEXT, fontsize=11)
    ax_mae.set_ylabel("km/h", color=MUTED)
    for ax in (ax_mse, ax_mae):
        ax.set_xlabel("epoch", color=MUTED)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
    ax_mae.legend(frameon=False, fontsize=9)
    train = "-".join(str(y) for y in (first["train_seasons"][0], first["train_seasons"][-1]))
    val = ",".join(str(y) for y in first["val_seasons"])
    fig.suptitle(
        f"{circuit} specialists, seed {seed}: train {train}, validation {val}",
        x=0.01, ha="left", color=TEXT, fontsize=12,
    )
    fig.text(0.01, -0.04, baseline_text, fontsize=8, color=MUTED)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--circuit", choices=CANONICAL_CIRCUITS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    records = load_records(args.circuit, args.seed)
    if not records:
        parser.error(f"no validation records for {args.circuit} seed {args.seed}")
    out = ROOT / "results" / args.circuit.lower() / f"learning_curves_seed{args.seed}.png"
    print(plot(args.circuit, args.seed, records, out).relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
