"""Historical-replay demo: precomputed speed forecasts and the 4 by 4 matrices.

Run from the repository root:

    .venv/bin/streamlit run app/streamlit_app.py

The app reads replay files from results/demo/ (see src/f1_forecasting/replay.py)
and matrix CSVs from results/. It never loads FastF1 or runs a network.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.f1_forecasting.evaluate import POINT_HORIZONS_S
from src.f1_forecasting.model import FORECAST_STEPS, INPUT_STEPS, SAMPLE_RATE_HZ
from src.f1_forecasting.replay import (
    DEMO_DIR,
    MATRIX_KINDS,
    describe_replay,
    lap_windows,
    load_matrix_rows,
    load_replay,
    matrix_table,
    replay_catalog,
    window_errors,
)

REPLAY_LABEL = "Historical replay: recorded race telemetry, not a live feed."
DT = 1.0 / SAMPLE_RATE_HZ

st.set_page_config(page_title="F1 speed forecasts: historical replay", layout="wide")


@st.cache_data
def _catalog(directory: str, signature: tuple) -> list[dict]:
    # ``signature`` (name, size, mtime per file) refreshes the cache when files change.
    return replay_catalog(directory)


# A recorded race is ~50 MB in memory, so keep only a few and load only the one picked.
@st.cache_data(max_entries=3)
def _replay(path: str, signature: tuple) -> dict:
    return load_replay(path)


def _signature(paths) -> tuple:
    stats = [(str(p), Path(p).stat()) for p in paths]
    return tuple((p, st_.st_size, st_.st_mtime_ns) for p, st_ in stats)


@st.cache_data
def _matrix_rows(results_dir: str) -> dict:
    return load_matrix_rows(results_dir)


def _banner(replay: dict) -> None:
    st.caption(REPLAY_LABEL)
    if replay["data"] == "synthetic":
        st.warning("Synthetic fixture: not FastF1 data and not a trained model.")
    if replay["split"] != "test":
        st.info(
            f"These windows are from the {replay['split']} split, not a frozen held-out test set. "
            "Test replays are exported only after configurations are frozen."
        )


def forecast_view(demo_dir: Path) -> None:
    files = sorted(demo_dir.glob("*.npz")) if demo_dir.is_dir() else []
    catalog = _catalog(str(demo_dir), _signature(files))
    if not catalog:
        st.error(
            f"No replay files in {demo_dir}. Create one with "
            "`python -m src.f1_forecasting.replay --fixture` or from a checkpoint (see README)."
        )
        return
    c1, c2, c3 = st.columns([1, 1, 2])
    test_circuit = c1.selectbox("Test circuit", sorted({e["test_circuit"] for e in catalog}))
    on_circuit = [e for e in catalog if e["test_circuit"] == test_circuit]
    weekend = c2.selectbox("Session (weekend)", sorted({w for e in on_circuit for w in e["weekends"]}))
    candidates = {e["path"]: e for e in on_circuit if weekend in e["weekends"]}
    model_path = c3.selectbox("Trained model", list(candidates), format_func=lambda p: describe_replay(candidates[p]))
    replay = _replay(model_path, _signature([model_path]))
    _banner(replay)

    c4, c5 = st.columns(2)
    in_weekend = replay["weekend"] == weekend
    driver = c4.selectbox("Driver", sorted(set(replay["driver"][in_weekend])))
    laps = sorted({int(x) for x in replay["lap"][in_weekend & (replay["driver"] == driver)]})
    lap = c5.selectbox("Lap", laps)
    positions = lap_windows(replay, weekend=weekend, driver=driver, lap=lap)
    lap_start = float(replay["cutoff_time"][positions[0]]) - (INPUT_STEPS - 1) * DT
    offsets = [float(replay["cutoff_time"][p]) - lap_start for p in positions]
    choice = st.select_slider(
        "Prediction cutoff (seconds after this lap's first kept input step)",
        options=list(range(len(positions))),
        value=len(positions) // 2,
        format_func=lambda i: f"{offsets[i]:.2f}",
    )
    position = int(positions[choice])

    has_traffic = "y_pred_traffic_aware" in replay
    shown = st.multiselect(
        "Forecasts to show",
        ["driver-only", "traffic-aware", "persistence", "linear"] if has_traffic else ["driver-only", "persistence", "linear"],
        default=["driver-only", "traffic-aware", "persistence"] if has_traffic else ["driver-only", "persistence"],
    )

    history_t = (np.arange(INPUT_STEPS) - (INPUT_STEPS - 1)) * DT
    future_t = np.arange(1, FORECAST_STEPS + 1) * DT
    series = {
        "driver-only": (replay["y_pred"][position], "tab:blue", "-"),
        "traffic-aware": (replay["y_pred_traffic_aware"][position] if has_traffic else None, "tab:purple", "-"),
        "persistence": (replay["persistence"][position], "0.4", "--"),
        "linear": (replay["linear"][position], "tab:green", ":"),
    }
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(history_t, replay["speed_history"][position], "o-", ms=3, color="black", label="observed history")
    ax.plot(future_t, replay["y_true"][position], "o-", ms=4, color="tab:orange", label="actual future speed")
    for name in shown:
        values, color, style = series[name]
        if values is not None:
            ax.plot(np.r_[0.0, future_t], np.r_[replay["speed_history"][position][-1], values], style, color=color, lw=2, label=f"{name} forecast")
    ax.axvline(0.0, color="k", lw=1)
    ax.text(0.0, ax.get_ylim()[1], " prediction cutoff", va="top", fontsize=9)
    ax.axvspan(0.0, future_t[-1], color="tab:orange", alpha=0.07)
    ax.set_xlabel("Seconds relative to the prediction cutoff")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title(f"{test_circuit} {weekend}, {driver} lap {lap} (historical replay)", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    errors = window_errors(replay, position)
    st.caption("Mean absolute error over this window's 2 s forecast (km/h). One window is an anecdote, not a result.")
    st.dataframe(pd.DataFrame([errors]).round(2), hide_index=True)


def matrix_view(results_dir: Path) -> None:
    st.caption(REPLAY_LABEL)
    rows = _matrix_rows(str(results_dir))
    long = rows.get("error_matrix_long.csv", pd.DataFrame())
    if long.empty:
        st.error(f"No error_matrix_long.csv files under {results_dir}. Export metrics with `python -m src.evaluate`.")
        return
    c1, c2, c3 = st.columns(3)
    kind = c1.selectbox("Matrix", list(MATRIX_KINDS))
    horizons = ["full"] + [f"{h:g}s" for h in POINT_HORIZONS_S]
    horizon = c2.selectbox("Horizon", horizons)
    seed = c3.selectbox("Seed", sorted({int(s) for s in long["seed"]}))
    try:
        table, sources = matrix_table(rows, kind, horizon=horizon, seed=seed)
    except ValueError as exc:
        st.error(str(exc))
        return
    run_ids = sorted({str(r) for col in ("run_id", "driver_only_run_id", "traffic_aware_run_id") if col in sources for r in sources[col]})
    if any("synthetic" in r for r in run_ids):
        st.warning("Some cells come from a synthetic run (run id contains 'synthetic'): not FastF1 data and not a trained model.")
    unit = "km/h, positive means traffic context helped" if kind.startswith("improvement") else "km/h MAE, lower is better"
    st.markdown(f"**{kind}**, horizon {horizon}, seed {seed} ({unit}). Rows: training circuit. Columns: test circuit.")
    st.dataframe(table.round(2), width="stretch")
    st.caption(
        "Compare models within a test column. Circuits differ in speed and braking, so raw errors "
        "across columns do not rank models. Blank cells have not been exported yet."
    )
    if not sources.empty:
        with st.expander("Source rows"):
            st.dataframe(sources, hide_index=True)


def main() -> None:
    st.title("F1 speed forecasts")
    view = st.sidebar.radio("View", ["Forecast replay", "4 by 4 comparison"])
    demo_dir = Path(st.sidebar.text_input("Replay folder", str(DEMO_DIR)))
    results_dir = Path(st.sidebar.text_input("Results folder", str(ROOT / "results")))
    if view == "Forecast replay":
        forecast_view(demo_dir)
    else:
        matrix_view(results_dir)


main()
