"""Local page for the Silverstone speed results and a historical replay.

The page shows the saved 2024 validation scores and runs the saved
checkpoints on one lap from a race the viewer picks. The picker lists the
train and validation seasons only. The 2025 test race is not loaded.

Run from the repository root:

    .venv/bin/python -m src.f1_forecasting.demo

Then open http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

import numpy as np

from src.f1_forecasting.laps import load_race_lap_table, training_seasons
from src.f1_forecasting.model import (
    DRIVER_ONLY,
    DRIVER_ONLY_CHANNELS,
    FORECAST_STEPS,
    INPUT_STEPS,
    SAMPLE_RATE_HZ,
    TRAFFIC_AWARE,
    load_forecaster,
)
from src.f1_forecasting.train import ROOT
from src.f1_forecasting.windows import ForecastWindows, build_windows

HOST = "127.0.0.1"
PORT = 8765
CIRCUIT = "Silverstone"

_LOCK = threading.Lock()
_WINDOWS: dict[int, ForecastWindows] = {}
_MODELS: dict[str, object] = {}


def demo_seasons() -> list[dict]:
    """Train and validation years the page is allowed to open."""

    train_years, val_years = training_seasons()
    seasons = [{"season": year, "split": "train"} for year in train_years]
    seasons.extend({"season": year, "split": "validation"} for year in val_years)
    return seasons


def results_summary(root=ROOT) -> dict:
    """Headline 2024 scores. These are validation numbers, not a test score."""

    traffic_path = root / "results" / "silverstone" / "traffic-aware_seed0_validation.json"
    driver_path = root / "results" / "silverstone" / "driver-only_seed0_validation.json"
    traffic = json.loads(traffic_path.read_text(encoding="utf-8"))
    driver = json.loads(driver_path.read_text(encoding="utf-8"))
    if traffic.get("test_scored") or driver.get("test_scored"):
        raise ValueError("the demo summaries must leave the test race unscored")
    return {
        "circuit": CIRCUIT,
        "validation_season": 2024,
        "test_scored": False,
        "shared_validation_windows": int(traffic["window_val_rows"]),
        "traffic_aware_mae_kmh": float(traffic["best_validation_mae_kmh"]),
        "driver_only_shared_mae_kmh": float(traffic["driver_only_shared_window_validation_mae_kmh"]),
        "persistence_mae_kmh": float(traffic["validation_persistence_mae_kmh"]),
        "driver_only_full_validation_mae_kmh": float(driver["best_validation_mae_kmh"]),
        "driver_only_full_validation_windows": int(driver["window_val_rows"]),
        "note": (
            "These scores are on the 2024 British Grand Prix, which was used "
            "to choose the checkpoints. The 2025 race is not loaded here."
        ),
    }


def race_options(windows: ForecastWindows) -> dict:
    """Drivers and laps that still have at least one forecast window."""

    laps: dict[str, set[int]] = {}
    for example in windows.example_ids:
        if not isinstance(example.lap, int):
            continue
        laps.setdefault(example.driver, set()).add(example.lap)
    return {
        "drivers": sorted(laps),
        "laps": {driver: sorted(numbers) for driver, numbers in laps.items()},
    }


def window_indexes(windows: ForecastWindows, driver: str, lap: int) -> list[int]:
    return [
        index
        for index, example in enumerate(windows.example_ids)
        if example.driver == driver and example.lap == lap
    ]


def replay_payload(
    windows: ForecastWindows,
    driver: str,
    lap: int,
    index: int | None,
    predict_driver: Callable[[np.ndarray], np.ndarray],
    predict_traffic: Callable[[np.ndarray], np.ndarray],
) -> dict:
    """One saved window: history, the recorded next 2 s, and both forecasts."""

    matches = window_indexes(windows, driver, lap)
    if not matches:
        raise KeyError(f"no window for {driver} lap {lap}")
    if index is None:
        chosen = len(matches) // 2
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(matches):
        raise IndexError(f"window index must be from 0 to {len(matches) - 1}")
    else:
        chosen = index
    row = matches[chosen]
    example = windows.example_ids[row]
    sample = np.asarray(windows.inputs[row], dtype=np.float64)
    actual = np.asarray(windows.targets[row], dtype=np.float64)
    if sample.shape[1] < len(DRIVER_ONLY_CHANNELS):
        raise ValueError("window is missing the driver-only channels")
    history = sample[:, 0]
    driver_forecast = np.asarray(predict_driver(sample[:, : len(DRIVER_ONLY_CHANNELS)]), dtype=np.float64)
    traffic_forecast = np.asarray(predict_traffic(sample), dtype=np.float64)
    if driver_forecast.shape != (FORECAST_STEPS,) or traffic_forecast.shape != (FORECAST_STEPS,):
        raise ValueError("each forecast must contain 8 speeds")
    persistence = np.repeat(float(history[-1]), FORECAST_STEPS)
    history_time = (np.arange(INPUT_STEPS) - (INPUT_STEPS - 1)) / SAMPLE_RATE_HZ
    future_time = (np.arange(FORECAST_STEPS) + 1) / SAMPLE_RATE_HZ
    ahead_valid = None
    gap_m = None
    if "car_ahead_valid" in windows.channels:
        ahead_column = windows.channels.index("car_ahead_valid")
        ahead_valid = float(sample[-1, ahead_column])
    if "distance_to_car_ahead" in windows.channels and ahead_valid == 1.0:
        gap_m = float(sample[-1, windows.channels.index("distance_to_car_ahead")])
    return {
        "driver": example.driver,
        "lap": int(example.lap) if isinstance(example.lap, int) else example.lap,
        "cutoff_time_s": float(example.cutoff_time),
        "window_index": chosen,
        "window_count": len(matches),
        "history_time_s": _numbers(history_time),
        "history_speed_kmh": _numbers(history),
        "future_time_s": _numbers(future_time),
        "actual_speed_kmh": _numbers(actual),
        "driver_only_speed_kmh": _numbers(driver_forecast),
        "traffic_aware_speed_kmh": _numbers(traffic_forecast),
        "persistence_speed_kmh": _numbers(persistence),
        "driver_only_mae_kmh": _mae(driver_forecast, actual),
        "traffic_aware_mae_kmh": _mae(traffic_forecast, actual),
        "persistence_mae_kmh": _mae(persistence, actual),
        "ahead_valid_at_cutoff": ahead_valid,
        "gap_m_at_cutoff": gap_m,
        "horizons": _horizons(future_time, actual, driver_forecast, traffic_forecast),
    }


def _horizons(future_time, actual, driver_forecast, traffic_forecast) -> list[dict]:
    wanted = {0.5: "0.5 s", 1.0: "1 s", 2.0: "2 s"}
    rows = []
    for step, label in wanted.items():
        matches = np.flatnonzero(np.abs(future_time - step) < 1e-6)
        if matches.size != 1:
            continue
        point = int(matches[0])
        rows.append(
            {
                "label": label,
                "actual_kmh": float(actual[point]),
                "driver_only_kmh": float(driver_forecast[point]),
                "traffic_aware_kmh": float(traffic_forecast[point]),
            }
        )
    return rows


def _mae(predicted: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


def _numbers(values: np.ndarray) -> list[float]:
    return [float(value) for value in np.asarray(values, dtype=np.float64)]


def windows_for_season(season: int) -> ForecastWindows:
    """Load one cached British Grand Prix and cut forecast windows.

    ``load_race_lap_table`` refuses the test season, so this cannot open 2025.
    """

    with _LOCK:
        cached = _WINDOWS.get(season)
        if cached is not None:
            return cached
        frame, _skipped = load_race_lap_table(CIRCUIT, season, traffic=True)
        built = build_windows(frame)
        _WINDOWS[season] = built
        return built


def _checkpoint(variant: str):
    with _LOCK:
        cached = _MODELS.get(variant)
        if cached is not None:
            return cached
        path = ROOT / "checkpoints" / f"silverstone_{variant}_seed0.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing {path.relative_to(ROOT)}. Train that variant before opening a replay."
            )
        loaded = load_forecaster(path)
        _MODELS[variant] = loaded
        return loaded


def _predict_driver(window: np.ndarray) -> np.ndarray:
    return _checkpoint(DRIVER_ONLY).predict(window)


def _predict_traffic(window: np.ndarray) -> np.ndarray:
    return _checkpoint(TRAFFIC_AWARE).predict(window)


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
            body = PAGE.encode("utf-8")
            self._send(200, "text/html; charset=utf-8", body)
            return
        if path == "/api/results":
            self._json(200, {"results": results_summary(), "seasons": demo_seasons()})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        try:
            payload = self._read_json()
        except ValueError as exc:
            self._json(400, {"error": str(exc)})
            return
        try:
            if path == "/api/race":
                season = _season(payload)
                windows = windows_for_season(season)
                options = race_options(windows)
                self._json(200, {"season": season, **options})
                return
            if path == "/api/predict":
                season = _season(payload)
                driver = str(payload.get("driver", "")).strip()
                lap = payload.get("lap")
                if not driver or isinstance(lap, bool) or not isinstance(lap, int):
                    raise ValueError("choose a driver and a lap")
                windows = windows_for_season(season)
                index = payload.get("index")
                if index is not None and not isinstance(index, int):
                    raise ValueError("window index must be an integer")
                replay = replay_payload(
                    windows,
                    driver,
                    lap,
                    index,
                    _predict_driver,
                    _predict_traffic,
                )
                self._json(200, replay)
                return
        except FileNotFoundError as exc:
            self._json(404, {"error": str(exc)})
            return
        except (KeyError, IndexError, ValueError, RuntimeError) as exc:
            self._json(400, {"error": str(exc)})
            return
        self._json(404, {"error": "not found"})

    def log_message(self, fmt: str, *args) -> None:
        return

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > 20_000:
            raise ValueError("expected a small JSON body")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("body must be JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("body must be a JSON object")
        return payload

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body)

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _season(payload: dict) -> int:
    season = payload.get("season")
    allowed = {row["season"] for row in demo_seasons()}
    if isinstance(season, bool) or not isinstance(season, int) or season not in allowed:
        raise ValueError("choose a 2022, 2023, or 2024 British Grand Prix")
    return season


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Silverstone speed forecast</title>
<style>
  :root { color-scheme: light; }
  body { margin: 0; font-family: Georgia, "Iowan Old Style", serif; color: #1a1a1a; background: #f6f3ee; }
  main { max-width: 920px; margin: 0 auto; padding: 32px 20px 64px; }
  h1 { font-weight: 500; font-size: 2rem; margin: 0 0 8px; }
  p { line-height: 1.45; }
  .lede { max-width: 40rem; color: #333; }
  .scores { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 24px 0; }
  .score { background: white; border: 1px solid #ddd4c8; padding: 16px; }
  .score b { display: block; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 1.8rem; font-weight: 600; }
  .score span { font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.85rem; color: #444; }
  form, .replay { background: white; border: 1px solid #ddd4c8; padding: 16px; margin-top: 16px; }
  label { font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.85rem; display: block; margin-bottom: 10px; }
  select, input[type="range"], button { font: inherit; }
  select { margin-left: 8px; }
  button { font-family: ui-sans-serif, system-ui, sans-serif; background: #1a1a1a; color: white; border: 0; padding: 8px 14px; cursor: pointer; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .row { display: flex; flex-wrap: wrap; gap: 12px 20px; align-items: end; }
  #status, #detail { font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.9rem; }
  svg { width: 100%; height: auto; background: #fbfaf8; }
  .legend { display: flex; gap: 16px; flex-wrap: wrap; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.8rem; margin-top: 8px; }
  .swatch { display: inline-block; width: 14px; height: 3px; margin-right: 6px; vertical-align: middle; }
  table { border-collapse: collapse; font-family: ui-sans-serif, system-ui, sans-serif; font-size: 0.9rem; margin-top: 12px; }
  td, th { border-bottom: 1px solid #eee; text-align: right; padding: 4px 10px; }
  th:first-child, td:first-child { text-align: left; }
  @media (max-width: 700px) { .scores { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
  <h1>Silverstone speed forecast</h1>
  <p class="lede" id="note">Loading the saved scores.</p>
  <section class="scores" id="scores"></section>
  <form id="picker">
    <div class="row">
      <label>Race
        <select id="season"></select>
      </label>
      <button type="button" id="load">Load race</button>
    </div>
    <div class="row" id="choices" hidden>
      <label>Driver
        <select id="driver"></select>
      </label>
      <label>Lap
        <select id="lap"></select>
      </label>
      <button type="button" id="show">Show the next 2 seconds</button>
    </div>
    <p id="status"></p>
  </form>
  <section class="replay" id="replay" hidden>
    <svg id="chart" viewBox="0 0 800 320" role="img" aria-label="Speed history and forecast"></svg>
    <div class="legend">
      <span><i class="swatch" style="background:#1a1a1a"></i>Last 10 s</span>
      <span><i class="swatch" style="background:#0b6e4f"></i>What happened</span>
      <span><i class="swatch" style="background:#b45309"></i>Driver-only</span>
      <span><i class="swatch" style="background:#1d4ed8"></i>Traffic-aware</span>
    </div>
    <label id="moment-label">Moment in the lap
      <input id="moment" type="range" min="0" value="0">
    </label>
    <p id="detail"></p>
    <table id="horizons"></table>
  </section>
</main>
<script>
const statusEl = document.querySelector("#status");
const scoresEl = document.querySelector("#scores");
const noteEl = document.querySelector("#note");
let raceLaps = {};

function card(title, value) {
  const node = document.createElement("div");
  node.className = "score";
  const number = document.createElement("b");
  number.textContent = value;
  const label = document.createElement("span");
  label.textContent = title;
  node.append(number, label);
  return node;
}

async function readJson(url, body) {
  const response = await fetch(url, body ? {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(body),
  } : undefined);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "request failed");
  return payload;
}

function fillSelect(select, rows) {
  select.replaceChildren();
  for (const row of rows) {
    const option = document.createElement("option");
    option.value = row.value;
    option.textContent = row.label;
    select.append(option);
  }
}

async function start() {
  const payload = await readJson("/api/results");
  const results = payload.results;
  noteEl.textContent = results.note;
  scoresEl.replaceChildren(
    card("Driver only", results.driver_only_shared_mae_kmh.toFixed(2) + " km/h"),
    card("Traffic aware", results.traffic_aware_mae_kmh.toFixed(2) + " km/h"),
    card("Repeat last speed", results.persistence_mae_kmh.toFixed(2) + " km/h"),
  );
  fillSelect(document.querySelector("#season"), payload.seasons.map((row) => ({
    value: String(row.season),
    label: row.season + " " + row.split,
  })));
}

document.querySelector("#load").addEventListener("click", async () => {
  const button = document.querySelector("#load");
  button.disabled = true;
  statusEl.textContent = "Loading that British Grand Prix from the local cache.";
  try {
    const season = Number(document.querySelector("#season").value);
    const race = await readJson("/api/race", {season});
    raceLaps = race.laps;
    fillSelect(document.querySelector("#driver"), race.drivers.map((driver) => ({value: driver, label: driver})));
    fillLaps();
    document.querySelector("#choices").hidden = false;
    statusEl.textContent = "Pick a driver and a lap. The forecast uses the saved models.";
  } catch (error) {
    statusEl.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

function fillLaps() {
  const driver = document.querySelector("#driver").value;
  const laps = raceLaps[driver] || [];
  fillSelect(document.querySelector("#lap"), laps.map((lap) => ({value: String(lap), label: "Lap " + lap})));
}

document.querySelector("#driver").addEventListener("change", fillLaps);

async function showPrediction(index) {
  const button = document.querySelector("#show");
  button.disabled = true;
  statusEl.textContent = "Running both models on that lap.";
  try {
    const body = {
      season: Number(document.querySelector("#season").value),
      driver: document.querySelector("#driver").value,
      lap: Number(document.querySelector("#lap").value),
    };
    if (index !== undefined) body.index = index;
    const replay = await readJson("/api/predict", body);
    draw(replay);
    const slider = document.querySelector("#moment");
    slider.max = String(replay.window_count - 1);
    slider.value = String(replay.window_index);
    document.querySelector("#replay").hidden = false;
    const ahead = replay.ahead_valid_at_cutoff === 1
      ? "A car was ahead, " + replay.gap_m_at_cutoff.toFixed(0) + " m at the cutoff."
      : "No car ahead was known at the cutoff, so the traffic channels are zero there.";
    document.querySelector("#detail").textContent =
      replay.driver + " lap " + replay.lap +
      ". This moment's average error is " +
      replay.driver_only_mae_kmh.toFixed(2) + " km/h driver-only and " +
      replay.traffic_aware_mae_kmh.toFixed(2) + " km/h traffic-aware. " + ahead;
    const table = document.querySelector("#horizons");
    table.replaceChildren();
    const head = document.createElement("tr");
    for (const label of ["Horizon", "Actual", "Driver only", "Traffic aware"]) {
      const cell = document.createElement("th");
      cell.textContent = label;
      head.append(cell);
    }
    table.append(head);
    for (const row of replay.horizons) {
      const tr = document.createElement("tr");
      for (const value of [row.label, row.actual_kmh.toFixed(1), row.driver_only_kmh.toFixed(1), row.traffic_aware_kmh.toFixed(1)]) {
        const cell = document.createElement("td");
        cell.textContent = value;
        tr.append(cell);
      }
      table.append(tr);
    }
    statusEl.textContent = "";
  } catch (error) {
    statusEl.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

document.querySelector("#show").addEventListener("click", () => showPrediction());
document.querySelector("#moment").addEventListener("change", (event) => {
  showPrediction(Number(event.target.value));
});

function draw(replay) {
  const svg = document.querySelector("#chart");
  svg.replaceChildren();
  const width = 800;
  const height = 320;
  const left = 48;
  const right = 16;
  const top = 16;
  const bottom = 32;
  const speeds = replay.history_speed_kmh.concat(
    replay.actual_speed_kmh,
    replay.driver_only_speed_kmh,
    replay.traffic_aware_speed_kmh,
  );
  const times = replay.history_time_s.concat(replay.future_time_s);
  const minSpeed = Math.min(...speeds) - 8;
  const maxSpeed = Math.max(...speeds) + 8;
  const minTime = Math.min(...replay.history_time_s);
  const maxTime = Math.max(...replay.future_time_s);
  const x = (time) => left + (time - minTime) / (maxTime - minTime) * (width - left - right);
  const y = (speed) => top + (maxSpeed - speed) / (maxSpeed - minSpeed) * (height - top - bottom);
  const ns = "http://www.w3.org/2000/svg";
  function add(name, attrs) {
    const node = document.createElementNS(ns, name);
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
    svg.append(node);
    return node;
  }
  add("line", {x1: x(0), y1: top, x2: x(0), y2: height - bottom, stroke: "#c8bfb2", "stroke-dasharray": "4 4"});
  add("text", {x: x(0) + 6, y: top + 12, fill: "#666", "font-size": "12", "font-family": "ui-sans-serif, system-ui, sans-serif"}).textContent = "cutoff";
  function line(xs, ys, color) {
    const points = xs.map((time, i) => x(time).toFixed(1) + "," + y(ys[i]).toFixed(1)).join(" ");
    add("polyline", {points, fill: "none", stroke: color, "stroke-width": "2.5"});
  }
  line(replay.history_time_s, replay.history_speed_kmh, "#1a1a1a");
  const future = [0].concat(replay.future_time_s);
  const actual = [replay.history_speed_kmh.at(-1)].concat(replay.actual_speed_kmh);
  line(future, actual, "#0b6e4f");
  line(future, [replay.history_speed_kmh.at(-1)].concat(replay.driver_only_speed_kmh), "#b45309");
  line(future, [replay.history_speed_kmh.at(-1)].concat(replay.traffic_aware_speed_kmh), "#1d4ed8");
  add("text", {x: 8, y: height / 2, fill: "#444", "font-size": "12", "font-family": "ui-sans-serif, system-ui, sans-serif", transform: "rotate(-90 8 " + (height / 2) + ")"}).textContent = "km/h";
}

start().catch((error) => { noteEl.textContent = error.message; });
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Serve the Silverstone replay page.")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        raise SystemExit("the demo binds to loopback only")
    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    print(f"Silverstone replay: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
