"""Serve the local Monza simulation, optionally with saved LSTM checkpoints.

    python -m src.monza.simulate
    python -m src.monza.simulate --run monza-seed0

The illustrative browser demo needs only the Python standard library.
Checkpoint inference additionally needs the existing NumPy/PyTorch stack.
"""

from __future__ import annotations

import argparse
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import threading
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "app" / "monza_sim"


def _load_forecaster(path):
    from src.f1_forecasting.model import load_forecaster
    return load_forecaster(path)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_window(payload: dict) -> list:
    if not isinstance(payload, dict) or payload.get("track") != "monza":
        raise ValueError("Saved Monza LSTMs accept the Monza circuit only")
    window = payload.get("window")
    if not isinstance(window, list) or len(window) != 40:
        raise ValueError("Expected 40 history steps")
    for row in window:
        if not isinstance(row, list) or len(row) != 14:
            raise ValueError("Expected all 14 channels in each history step")
        if any(isinstance(x, bool) or not isinstance(x, (float, int))
               or not math.isfinite(x) for x in row):
            raise ValueError("Telemetry must contain only finite numbers")
    return window


class Predictor:
    def __init__(self, run: str | None = None, *, checkpoint_dir: Path | None = None, seed: int = 0):
        if run and checkpoint_dir is not None:
            raise ValueError("Choose --run or --checkpoint-dir, not both")
        if seed < 0:
            raise ValueError("Seed must be non-negative")
        if run and (Path(run).name != run or run in {".", ".."}):
            raise ValueError("--run must name a folder inside checkpoints/monza")
        self.run = run
        self.models = {}
        self.lock = threading.Lock()
        self.relative_speed = "ahead_minus_ego"  # Browser and Monza adapter convention.
        directory = Path(checkpoint_dir) if checkpoint_dir is not None else ROOT / "checkpoints"
        paths = {variant: directory / f"monza_{variant}_seed{seed}.pt"
                 for variant in ("driver-only", "traffic-aware")}
        # The shared trainer uses flat names; the isolated Monza trainer uses run folders.
        if run is None and checkpoint_dir is None and not any(p.exists() for p in paths.values()):
            records = sorted((ROOT / "results" / "monza").glob("*/run.json"),
                             key=lambda p: p.stat().st_mtime, reverse=True)
            for record_path in records:
                candidate = json.loads(record_path.read_text())
                if (candidate.get("training_complete") and candidate.get("circuit") == "Monza"
                        and candidate.get("data") == "recorded" and candidate.get("seed") == seed):
                    run = record_path.parent.name
                    self.run = run
                    break
        record = None
        if run:
            record = json.loads((ROOT / "results" / "monza" / run / "run.json").read_text())
            if not record.get("training_complete"):
                raise ValueError("The selected paired training run is incomplete")
            self.relative_speed = record.get("relative_speed_definition")
            if self.relative_speed is None and record.get("preparation_version") == "monza-causal-integrated-gap-v1":
                self.relative_speed = "ahead_minus_ego"
            if self.relative_speed not in {"ahead_minus_ego", "ego_minus_ahead"}:
                raise ValueError("Run does not declare a supported relative-speed convention")
            paths = {variant: ROOT / "checkpoints" / "monza" / run / f"{variant}.pt"
                     for variant in paths}
        self.expected_files = [str(path) for path in paths.values()]
        if not run and checkpoint_dir is None and not any(p.exists() for p in paths.values()):
            return
        missing = [path.name for path in paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError("Missing trained Monza checkpoint(s): " + ", ".join(missing))
        if not run:
            self.run = f"monza_seed{seed}"
            self.relative_speed = "ego_minus_ahead"  # src/f1_forecasting/traffic.py
        for key, variant in (("driver", "driver-only"), ("traffic", "traffic-aware")):
            path = paths[variant]
            if record and record["models"][variant]["sha256"] != _digest(path):
                raise ValueError(f"Checkpoint hash changed: {variant}")
            model = _load_forecaster(path)
            if model.synthetic or model.circuit != "Monza" or model.variant != variant:
                raise ValueError("Only matching recorded-data Monza checkpoints are supported")
            self.models[key] = model

    def status(self):
        return {"trained": bool(self.models), "run": self.run,
                "expected_checkpoints": self.expected_files,
                "relative_speed_definition": self.relative_speed}

    def predict(self, payload: dict) -> dict:
        window = validate_window(payload)
        if not self.models:
            raise ValueError("No trained model connected; start the server with --run")
        import numpy as np

        array = np.asarray(window, dtype=float)
        if self.relative_speed == "ego_minus_ahead":
            array[:, 8] *= -1  # Adapt a copy; never mutate the simulator's history.
        with self.lock:
            result = {"driver": self.models["driver"].predict(array[:, :6]).tolist(),
                      "traffic": self.models["traffic"].predict(array).tolist()}
        return {**result, "source": "trained", "input_data": "synthetic"}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, predictor=None, **kwargs):
        self.predictor = predictor
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def json_response(self, value, code=200):
        data = json.dumps(value, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/status":
            self.json_response(self.predictor.status())
        elif urlparse(self.path).path in {"/", "/index.html", "/about.html", "/style.css",
                                           "/app.mjs", "/engine.mjs", "/camera.mjs", "/help.mjs", "/intro.mjs",
                                           "/monza_geometry.mjs"}:
            super().do_GET()
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404)
            return
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.json_response({"error": "Cross-origin prediction requests are disabled"}, 403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Request must be between 1 and 65536 bytes")
            payload = json.loads(self.rfile.read(length))
            self.json_response(self.predictor.predict(payload))
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.json_response({"error": str(exc)}, 400)

    def log_message(self, *_args):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--run", help="Completed Monza run with both recorded-data checkpoints")
    source.add_argument("--checkpoint-dir", type=Path, help="Folder containing monza_<variant>_seed<N>.pt")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    predictor = Predictor(args.run, checkpoint_dir=args.checkpoint_dir, seed=args.seed)
    handler = partial(Handler, predictor=predictor)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"AIM Labs F1 Analyzer: http://127.0.0.1:{server.server_port}", flush=True)
        print("Forecast source: " + (f"saved LSTMs ({predictor.run})" if predictor.models else "illustrative formulas; no trained LSTM"), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
